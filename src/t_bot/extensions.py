"""Extension lifecycle. Only validated descriptions enter the ADK graph."""

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import stat
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

import jsonschema
from pydantic import BaseModel, Field

from t_bot.build_activation import BuildActivation
from t_bot.config import Settings
from t_bot.dependencies import validate_requests
from t_bot.development_progress import DevelopmentEvent, ProgressCallback, ProgressReporter
from t_bot.errors import BotError
from t_bot.extension_files import FILES, ExtensionFiles, write_file
from t_bot.extension_generation import AGENT_TEMPLATE as AGENT_TEMPLATE
from t_bot.extension_generation import TOOL_TEMPLATE as TOOL_TEMPLATE
from t_bot.extension_generation import GenerationContract
from t_bot.extension_permissions import denied_permissions
from t_bot.extension_team import ExtensionTeam, TeamFailure
from t_bot.extension_validation import ExtensionValidation
from t_bot.manifest import Manifest
from t_bot.ollama import Ollama
from t_bot.sandbox import Sandbox
from t_bot.spec_approval import SpecReview
from t_bot.store import Store
from t_bot.tool_contract import explicit_tool_schemas


class AgentDescription(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    description: str = Field(max_length=2000)
    instruction: str = Field(min_length=1, max_length=16000)


class ExtensionRecord(BaseModel):
    manifest: Manifest
    digest: str
    build_id: str | None = None
    agent: AgentDescription | None = None
    active: bool = True


class Extensions:
    def __init__(self, settings: Settings, store: Store, sandbox: Sandbox, ollama: Ollama):
        self.settings = settings
        self.store = store
        self.sandbox = sandbox
        self.validation = ExtensionValidation(sandbox)
        self.ollama = ollama
        self.lock = asyncio.Lock()
        self.team = ExtensionTeam(settings, ollama)
        self.files = ExtensionFiles(settings.extensions_dir, store)
        self.busy: dict[str, str | None] = {}
        self._migrate_registry()

    def _migrate_registry(self) -> None:
        columns = self.store.connection.execute("PRAGMA table_info(extensions)").fetchall()
        if not any(row["name"] == "version" for row in columns):
            return
        with self.store.transaction() as db:
            db.execute("ALTER TABLE extensions RENAME TO legacy_extensions")
            db.execute(
                "CREATE TABLE extensions(id TEXT PRIMARY KEY, manifest TEXT NOT NULL, "
                "active INTEGER NOT NULL DEFAULT 0, deleted INTEGER NOT NULL DEFAULT 0)"
            )
            rows = db.execute(
                "SELECT * FROM legacy_extensions WHERE deleted=0 ORDER BY active DESC, version DESC"
            )
            migrated: set[str] = set()
            for row in rows:
                name = row["id"]
                if name in migrated:
                    continue
                data = json.loads(row["manifest"])
                data["manifest"].pop("version", None)
                record = ExtensionRecord.model_validate(data)
                target = self.files.directory(name)
                old = target / str(int(row["version"]))
                if old.is_symlink() or record.manifest.id != name:
                    raise BotError("Некоректний каталог старого розширення.")
                source = self.verified_source(record, old)
                for file, content in zip(
                    FILES,
                    (
                        source,
                        record.manifest.model_dump_json(indent=2).encode(),
                        self.files.read(old / "tests.py"),
                    ),
                    strict=True,
                ):
                    existing = self.files.read(target / file)
                    if existing is not None and existing != content:
                        raise BotError(f"Конфлікт міграції {name}/{file}.")
                    write_file(target / file, content)
                db.execute(
                    "INSERT INTO extensions(id,manifest,active) VALUES (?,?,?)",
                    (name, record.model_dump_json(), row["active"]),
                )
                migrated.add(name)
            db.execute("DROP TABLE legacy_extensions")

    def records(self, *, active_only: bool = True) -> list[ExtensionRecord]:
        query = "SELECT manifest, active FROM extensions WHERE deleted=0"
        if active_only:
            query += " AND active=1"
        return [
            ExtensionRecord.model_validate_json(row[0]).model_copy(
                update={"active": bool(row[1])},
            )
            for row in self.store.connection.execute(query)
        ]

    def get(self, extension_id: str, *, include_disabled: bool = False) -> ExtensionRecord:
        row = self.store.connection.execute(
            "SELECT manifest,active FROM extensions WHERE id=? AND deleted=0 AND (active=1 OR ?)",
            (extension_id, include_disabled),
        ).fetchone()
        if row is None:
            raise BotError("Розширення не знайдено.")
        return ExtensionRecord.model_validate_json(row[0]).model_copy(
            update={"active": bool(row[1])}
        )

    def directory(self, manifest: Manifest) -> Path:
        return self.files.directory(manifest.id)

    def check_graph(self, records: list[ExtensionRecord]) -> None:
        nodes = {record.manifest.id: record.manifest for record in records}
        for node in nodes.values():
            depth, current, seen = 0, node, set()
            while current.parent != "root":
                if current.id in seen:
                    raise BotError("Цикл у графі субагентів.")
                seen.add(current.id)
                parent = nodes.get(current.parent)
                if parent is None or parent.kind == "tool":
                    raise BotError(f"Батьківський агент {current.parent} не активний.")
                current = parent
                depth += 1
                if depth >= self.settings.max_delegation_depth:
                    raise BotError("Перевищено глибину делегування.")

    def verified_source(self, record: ExtensionRecord, directory: Path) -> bytes:
        snapshot = self.store.connection.execute(
            "SELECT source FROM extension_edits WHERE id=?", (record.manifest.id,)
        ).fetchone()
        if (
            snapshot
            and snapshot[0] is not None
            and hashlib.sha256(snapshot[0]).hexdigest() == record.digest
        ):
            return bytes(snapshot[0])
        path = directory / "extension.py"
        try:
            flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
            descriptor = os.open(path, flags)
            with os.fdopen(descriptor, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise BotError("Код розширення має бути звичайним файлом.")
                source = stream.read(64001)
        except OSError as exc:
            raise BotError("Не вдалося прочитати код збереженого розширення.") from exc
        if len(source) > 64000 or hashlib.sha256(source).hexdigest() != record.digest:
            raise BotError("Код розширення змінився після перевірки. Повторіть перевірку.")
        return source

    async def install(
        self,
        manifest: Manifest,
        source: str,
        user_id: int,
        *,
        tests: str = "",
        build_id: str | None = None,
    ) -> ExtensionRecord:
        self.settings.authorize(user_id)
        async with self.lock:
            if manifest.id in self.busy and (not build_id or self.busy[manifest.id] != build_id):
                raise BotError("Розширення вже редагується.")
            if manifest.kind != "tool":
                await self.ollama.require_model(manifest.model)
            pins = await self.sandbox.prepare_dependencies(manifest.dependencies)
            manifest = manifest.model_copy(update={"dependencies": pins})
            target = self.directory(manifest)
            edit = nullcontext(target) if manifest.id in self.busy else self.files.edit(manifest.id)
            with edit:
                result = await self.validation.validate_source(manifest, source, target)
                agent = AgentDescription.model_validate(result) if manifest.kind != "tool" else None
                if agent and agent.name != manifest.id:
                    raise BotError("Ім’я агента не відповідає маніфесту.")
                record = ExtensionRecord(
                    manifest=manifest,
                    build_id=build_id,
                    digest=hashlib.sha256(source.encode()).hexdigest(),
                    agent=agent,
                )
                self.check_graph(
                    [r for r in self.records() if r.manifest.id != manifest.id] + [record]
                )
                for filename, content in (
                    ("extension.py", source.encode()),
                    ("tests.py", tests.encode() if tests else None),
                    ("manifest.json", manifest.model_dump_json(indent=2).encode()),
                ):
                    if self.files.read(target / filename) != content:
                        write_file(target / filename, content)

                def publish(db: sqlite3.Connection) -> None:
                    db.execute(
                        "INSERT OR REPLACE INTO extensions(id,manifest,active) VALUES (?,?,1)",
                        (manifest.id, record.model_dump_json()),
                    )
                    db.execute("DELETE FROM extension_edits WHERE id=?", (manifest.id,))
                    self.store.audit(user_id, "extension.install", manifest.id)

                await self.store.write_transaction(publish)
            return record

    async def invoke(
        self, record: ExtensionRecord, payload: dict, user_id: int, *, offline: bool = False
    ) -> dict:
        self.settings.authorize(user_id)
        path = self.directory(record.manifest)
        source = self.verified_source(record, path)
        try:
            jsonschema.validate(payload, record.manifest.input_schema)
        except jsonschema.ValidationError as exc:
            raise BotError(f"Некоректні аргументи інструмента: {exc.message[:300]}") from exc
        await self.store.audit_async(user_id, "extension.invoke", record.manifest.id)
        result = await self.sandbox.execute(
            path,
            record.manifest.model_dump(),
            "invoke",
            payload,
            verified_source=source,
            offline=offline,
        )
        try:
            jsonschema.validate(result, record.manifest.output_schema)
        except jsonschema.ValidationError as exc:
            raise BotError("Результат не відповідає output_schema інструмента.") from exc
        return result

    async def manage(
        self,
        extension_id: str,
        action: str,
        user_id: int,
    ) -> str:
        self.settings.authorize(user_id)
        async with self.lock:
            if extension_id in self.busy:
                raise BotError("Розширення вже редагується.")
            active = self.records()
            if action == "enable":
                record = self.get(extension_id, include_disabled=True)
                path = self.directory(record.manifest)
                source = self.verified_source(record, path)
                await self.sandbox.execute(
                    path, record.manifest.model_dump(), "validate", {}, verified_source=source
                )
                self.check_graph([r for r in active if r.manifest.id != extension_id] + [record])
            elif action in {"disable", "delete"}:
                if not any(r.manifest.id == extension_id for r in self.records(active_only=False)):
                    raise BotError("Розширення не знайдено.")
                self.check_graph([r for r in active if r.manifest.id != extension_id])
            else:
                raise BotError("Невідома операція з розширенням.")

            def commit(db: sqlite3.Connection) -> None:
                db.execute("UPDATE extensions SET active=0 WHERE id=?", (extension_id,))
                if action == "enable":
                    db.execute(
                        "UPDATE extensions SET active=1 WHERE id=?",
                        (extension_id,),
                    )
                elif action == "delete":
                    db.execute("UPDATE extensions SET deleted=1 WHERE id=?", (extension_id,))
                self.store.audit(user_id, "extension." + action, extension_id)

            await self.store.write_transaction(commit)
            return f"{extension_id}: {action}; застосовується з наступного повідомлення."

    async def create(
        self,
        request: str,
        kind: str | None,
        extension_id: str,
        parent: str,
        model: str,
        user_id: int,
        dependencies: list[str] | None = None,
        input_from: str = "",
        permissions: list[str] | None = None,
        progress: ProgressCallback | None = None,
        review_spec: SpecReview | None = None,
        permission_request: str = "",
        update_mode: str = "",
    ) -> dict:
        """Build through the team and persist failures even before planning can begin."""
        self.settings.authorize(user_id)
        await self.team.history.retry_pending_activations()
        reporter = ProgressReporter(progress)
        reporter.emit(DevelopmentEvent("preparation", "started"))
        try:
            async with self.lock:
                if extension_id in self.busy:
                    raise BotError("Розширення вже редагується.")
                self.busy[extension_id] = None
            try:
                if kind is None or update_mode:
                    if update_mode not in {"extend", "rewrite"}:
                        raise BotError("Виберіть режим extend або rewrite.")
                    installed = self.get(extension_id).manifest
                    kind, parent, model = installed.kind, installed.parent, installed.model
                    permissions = list(installed.permissions)
                    if dependencies is None:
                        dependencies = installed.dependencies
                with self.files.edit(extension_id):
                    return await self._create(
                        request,
                        kind,
                        extension_id,
                        parent,
                        model,
                        user_id,
                        dependencies,
                        input_from,
                        permissions,
                        progress,
                        review_spec,
                        permission_request,
                        update_mode,
                    )
            finally:
                del self.busy[extension_id]
        except TeamFailure:
            raise
        except (BotError, ValueError, OSError, TimeoutError) as exc:
            report: dict = {
                "id": uuid4().hex,
                "user_id": user_id,
                "extension_id": extension_id,
                "request": request,
                "status": "failed",
                "stage": "preparation",
                "error": str(exc)[-2000:] or type(exc).__name__,
                "events": [],
            }
            await self.team.save(report)
            reporter.emit(
                DevelopmentEvent(
                    "preparation",
                    "failed",
                    report["id"],
                    detail="Причину збережено у звіті конвеєра.",
                )
            )
            raise TeamFailure(report) from exc

    def _existing_work(
        self, current: ExtensionRecord | None, directory: Path, update_mode: str
    ) -> tuple[dict | None, str, str]:
        if current is None:
            return None, "", ""
        candidate = {
            "manifest": current.manifest.model_dump(),
            "source": self.verified_source(current, directory).decode(),
        }
        instruction = "\nUpdate the shared working copy in place."
        if update_mode == "extend":
            tests = (self.files.read(directory / "tests.py") or b"").decode()
            return (
                candidate,
                tests,
                instruction
                + (
                    "\nPreserve the existing public behavior and add the requested changes. "
                    "Include regression coverage in the specification and the new QA suite."
                ),
            )
        if update_mode == "rewrite":
            instruction += (
                "\nRedesign the implementation under the same ID. Explicitly identify "
                "behavior replaced by the request in the specification."
            )
        return candidate, "", instruction

    async def _create(
        self,
        request: str,
        kind: str,
        extension_id: str,
        parent: str,
        model: str,
        user_id: int,
        dependencies: list[str] | None = None,
        input_from: str = "",
        permissions: list[str] | None = None,
        progress: ProgressCallback | None = None,
        review_spec: SpecReview | None = None,
        permission_request: str = "",
        update_mode: str = "",
    ) -> dict:
        self.settings.authorize(user_id)
        model = model or self.store.get("model:root", self.settings.default_model)
        reporter = ProgressReporter(progress)
        default_permissions = [] if kind == "tool" else ["workspace", "network"]
        base = Manifest.model_validate(
            {
                "id": extension_id,
                "kind": kind,
                "description": request[:2000],
                "parent": parent,
                "model": model,
                "entrypoint": "invoke" if kind == "tool" else "build_agent",
                "example_usage": request[:2000],
                "dependencies": [],
                "permissions": permissions if permissions is not None else default_permissions,
                "permission_policy": "enforced" if kind == "tool" else "legacy",
            }
        )
        if dependencies is not None:
            requests = validate_requests(dependencies)
            pins = await reporter.wait(
                self.sandbox.prepare_dependencies(requests),
                DevelopmentEvent("preparation", "running"),
            )
            base = base.model_copy(update={"dependencies": pins})
        producer = self._resolve_input_producer(request, extension_id, input_from)
        contract = GenerationContract.prepare(
            base,
            producer.manifest if producer is not None else None,
            fixed_permissions=permissions is not None,
            fixed_dependencies=dependencies is not None,
        ).restrict(denied_permissions(request + "\n" + permission_request))
        contract = contract.with_explicit_schemas(
            explicit_tool_schemas(request, permission_request)
        )

        directory = self.directory(base)
        current = next(
            (r for r in self.records(active_only=False) if r.manifest.id == extension_id), None
        )
        initial_candidate, regression_tests, existing = self._existing_work(
            current, directory, update_mode
        )

        async def execute_tests(generated: dict, tests: str) -> dict:
            return await self.validation.execute_tests(generated, tests, directory=directory)

        validation_request = request

        async def reference_values(generated: dict, _tests: str, spec: dict) -> dict:
            return await self.validation.reference_values(
                validation_request, generated["manifest"], spec
            )

        async def validate_candidate(generated: dict) -> dict:
            candidate = await self.validation.validate_candidate(
                validation_request, contract, generated, directory=directory
            )
            if regression_tests:
                result = await execute_tests(candidate, regression_tests)
                if not result.get("passed"):
                    details = (
                        result.get("feedback") or result.get("failures") or result.get("errors")
                    )
                    raise BotError(f"Регресія у чинних тестах: {str(details)[:2000]}")
                candidate.setdefault("smoke_result", {})["regression_tests"] = result["tests_run"]
            return candidate

        async def approve(spec: dict) -> dict:
            nonlocal request, validation_request, contract
            assert review_spec is not None
            approved = await review_spec(spec)
            request = approved["objective"]
            validation_request = "\n".join([request, *approved.get("requirements", [])])
            contract = contract.restrict(denied_permissions(validation_request))
            schema.update(contract.schema())
            return approved

        prompt = contract.prompt(request, self.settings.allowed_dependencies)
        schema = contract.schema()
        reporter.emit(DevelopmentEvent("preparation", "completed"))
        build = await self.team.run(
            request=request,
            extension_id=extension_id,
            user_id=user_id,
            model=model,
            developer_context=prompt + existing,
            regression_tests=regression_tests,
            initial_candidate=initial_candidate,
            review_spec=approve if review_spec else None,
            approved_context=lambda: (
                contract.prompt(request, self.settings.allowed_dependencies, approved=True)
                + existing
            ),
            developer_schema=schema,
            kind=base.kind,
            validate=validate_candidate,
            execute_tests=execute_tests,
            reference_values=reference_values,
            progress=progress,
        )
        generated = build["candidate"]
        candidate = Manifest.model_validate(generated["manifest"])
        self.busy[extension_id] = build["team_run_id"]
        record = await self._activate_build(build, candidate, user_id, reporter)
        return {
            "status": "active",
            "updated": current is not None,
            "manifest": record.manifest.model_dump(),
            "source": generated["source"],
            "validation": "passed",
            "usage": candidate.example_usage,
            "team_run_id": build["team_run_id"],
            "report_command": "/build " + build["team_run_id"],
            "qa": build["qa"],
            "review": build["review"],
            "input_from": contract.input_from,
            "pipeline": contract.composition(candidate.id),
            **({"report_pending": True} if build.get("report_pending") else {}),
        }

    def _resolve_input_producer(
        self, request: str, extension_id: str, input_from: str
    ) -> ExtensionRecord | None:
        """Find an explicitly selected tool or the first active, named tool in the request."""
        producer = self.get(input_from) if input_from else None
        if producer is None:
            for record in self.records():
                if (
                    record.manifest.kind == "tool" and record.manifest.id != extension_id
                ) and re.search(r"\b" + re.escape(record.manifest.id) + r"\b", request):
                    producer = record
                    break
        if producer is not None and producer.manifest.kind != "tool":
            raise BotError("input_from має посилатися на інструмент, який повертає дані.")
        return producer

    async def _activate_build(
        self, build: dict, candidate: Manifest, user_id: int, reporter: ProgressReporter
    ) -> ExtensionRecord:
        activation = BuildActivation(self, self.team.history)
        return await activation.activate(build, candidate, user_id, reporter)
