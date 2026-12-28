"""Versioned extension lifecycle. Only validated descriptions enter the ADK graph."""

import ast
import asyncio
import hashlib
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path
from uuid import uuid4

import jsonschema
from pydantic import BaseModel, Field

from t_bot.candidate_validation import verify_smoke_result
from t_bot.config import Settings
from t_bot.dependencies import validate_requests
from t_bot.development_progress import DevelopmentEvent, ProgressCallback, ProgressReporter
from t_bot.errors import BotError
from t_bot.extension_generation import AGENT_TEMPLATE as AGENT_TEMPLATE
from t_bot.extension_generation import TOOL_TEMPLATE as TOOL_TEMPLATE
from t_bot.extension_generation import GenerationContract
from t_bot.extension_team import ExtensionTeam, TeamFailure
from t_bot.image_quality import IMAGE_SUFFIXES, image_contract, random_image_request
from t_bot.manifest import Manifest
from t_bot.ollama import Ollama
from t_bot.qa_expectations import math_expressions, math_semantics
from t_bot.sandbox import Sandbox
from t_bot.store import Store


class AgentDescription(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    description: str = Field(max_length=2000)
    instruction: str = Field(min_length=1, max_length=16000)


class ExtensionRecord(BaseModel):
    manifest: Manifest
    digest: str
    agent: AgentDescription | None = None
    active: bool = True


class Extensions:
    def __init__(self, settings: Settings, store: Store, sandbox: Sandbox, ollama: Ollama):
        self.settings = settings
        self.store = store
        self.sandbox = sandbox
        self.ollama = ollama
        self.lock = asyncio.Lock()
        self.team = ExtensionTeam(settings, ollama)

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

    def get(self, extension_id: str, version: int | None = None) -> ExtensionRecord:
        clause = "active=1" if version is None else "version=?"
        args = (extension_id,) if version is None else (extension_id, version)
        row = self.store.connection.execute(
            f"SELECT manifest,active FROM extensions WHERE id=? AND deleted=0 AND {clause}",
            args,
        ).fetchone()
        if row is None:
            raise BotError("Розширення або версію не знайдено.")
        return ExtensionRecord.model_validate_json(row[0]).model_copy(
            update={"active": bool(row[1])},
        )

    def next_version(self, extension_id: str) -> int:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", extension_id):
            raise BotError("Некоректний ID розширення.")
        row = self.store.connection.execute(
            "SELECT COALESCE(MAX(version),0)+1 FROM extensions WHERE id=?",
            (extension_id,),
        ).fetchone()
        next_version = int(row[0])
        directory = self.settings.extensions_dir / extension_id
        if directory.exists() and not directory.is_symlink():
            versions = [int(path.name) for path in directory.iterdir() if path.name.isdecimal()]
            if versions:
                next_version = max(next_version, max(versions) + 1)
        return next_version

    def directory(self, manifest: Manifest) -> Path:
        path = self.settings.extensions_dir / manifest.id / str(manifest.version)
        if not path.resolve().is_relative_to(self.settings.extensions_dir):
            raise BotError("Шлях розширення виходить за межі сховища.")
        if any(part.is_symlink() for part in (path.parent, path)):
            raise BotError("Символічні посилання в сховищі розширень заборонені.")
        return path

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

    @staticmethod
    def verified_source(record: ExtensionRecord, directory: Path) -> bytes:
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
            raise BotError("Код розширення змінився після перевірки. Створіть нову версію.")
        return source

    async def validate_source(
        self,
        manifest: Manifest,
        source: str,
        directory: Path,
        *,
        validation_workspace: Path | None = None,
    ) -> dict:
        if len(source.encode()) > 64000:
            raise BotError("Код розширення завеликий.")
        try:
            tree = ast.parse(source)
            if not any(
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and node.name == manifest.entrypoint
                for node in tree.body
            ):
                raise ValueError("Entrypoint must be a top-level function")
            for schema in (manifest.input_schema, manifest.output_schema):
                # Match jsonschema.validate (used by both host and worker) rather than
                # applying the newest metaschema to a contract written in another draft.
                jsonschema.validators.validator_for(schema).check_schema(schema)
            (directory / "extension.py").write_text(source)
            return await self.sandbox.execute(
                directory,
                manifest.model_dump(),
                "validate",
                {},
                verified_source=source.encode(),
                validation_workspace=validation_workspace,
            )
        except (SyntaxError, ValueError, jsonschema.SchemaError) as exc:
            raise BotError(f"Некоректний контракт розширення: {str(exc)[:500]}") from exc

    async def install(
        self, manifest: Manifest, source: str, user_id: int, *, tests: str = ""
    ) -> ExtensionRecord:
        self.settings.authorize(user_id)
        async with self.lock:
            if manifest.version != self.next_version(manifest.id):
                raise BotError("Версія вже існує або не є наступною.")
            if manifest.kind != "tool":
                await self.ollama.require_model(manifest.model)
            pins = await self.sandbox.prepare_dependencies(manifest.dependencies)
            manifest = manifest.model_copy(update={"dependencies": pins})
            target = self.directory(manifest)
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.TemporaryDirectory(dir=target.parent, prefix="staging-") as temporary:
                staging = Path(temporary)
                result = await self.validate_source(manifest, source, staging)
                agent = AgentDescription.model_validate(result) if manifest.kind != "tool" else None
                if agent and agent.name != manifest.id:
                    raise BotError("Ім’я агента не відповідає маніфесту.")
                record = ExtensionRecord(
                    manifest=manifest,
                    digest=hashlib.sha256(source.encode()).hexdigest(),
                    agent=agent,
                )
                self.check_graph(
                    [r for r in self.records() if r.manifest.id != manifest.id] + [record]
                )
                if tests:
                    (staging / "tests.py").write_text(tests)
                (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2))
                await self.store.retry_write(
                    lambda: self.publish_staged(record, staging, target, user_id)
                )
            return record

    def publish_staged(
        self, record: ExtensionRecord, staging: Path, target: Path, user_id: int
    ) -> None:
        """Publish a validated build without yielding between file and registry changes."""
        manifest = record.manifest
        published = False
        try:
            with self.store.transaction() as db:
                if target.exists() or target.is_symlink():
                    raise BotError("Версія вже існує.")
                staging.rename(target)
                published = True
                db.execute("UPDATE extensions SET active=0 WHERE id=?", (manifest.id,))
                db.execute(
                    "INSERT INTO extensions(id,version,manifest,active) VALUES (?,?,?,1)",
                    (manifest.id, manifest.version, record.model_dump_json()),
                )
                self.store.audit(user_id, "extension.install", f"{manifest.id}:{manifest.version}")
        except BaseException:
            if published:
                # The previous build remains active after rollback. Remove only our build.
                shutil.rmtree(target)
            raise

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
        version: int | None = None,
    ) -> str:
        self.settings.authorize(user_id)
        async with self.lock:
            active = self.records()
            if action in {"enable", "rollback"}:
                if version is None:
                    raise BotError("Вкажіть версію для активації або відкату.")
                record = self.get(extension_id, version)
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

            def commit() -> None:
                with self.store.transaction() as db:
                    db.execute("UPDATE extensions SET active=0 WHERE id=?", (extension_id,))
                    if action in {"enable", "rollback"}:
                        db.execute(
                            "UPDATE extensions SET active=1 WHERE id=? AND version=?",
                            (extension_id, version),
                        )
                    elif action == "delete":
                        db.execute("UPDATE extensions SET deleted=1 WHERE id=?", (extension_id,))
                    self.store.audit(user_id, "extension." + action, extension_id)

            await self.store.retry_write(commit)
            return f"{extension_id}: {action}; застосовується з наступного повідомлення."

    async def create(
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
    ) -> dict:
        """Build through the team and persist failures even before planning can begin."""
        self.settings.authorize(user_id)
        reporter = ProgressReporter(progress)
        reporter.emit(DevelopmentEvent("preparation", "started"))
        try:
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
            )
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
    ) -> dict:
        self.settings.authorize(user_id)
        model = model or self.store.get("model:root", self.settings.default_model)
        reporter = ProgressReporter(progress)
        base = Manifest.model_validate(
            {
                "id": extension_id,
                "kind": kind,
                "version": self.next_version(extension_id),
                "description": request[:2000],
                "parent": parent,
                "model": model,
                "entrypoint": "invoke" if kind == "tool" else "build_agent",
                "example_usage": request[:2000],
                "dependencies": [],
                "permissions": permissions if permissions is not None else ["workspace", "network"],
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
        )

        async def reference_values(generated: dict, _tests: str, spec: dict) -> dict:
            return await self._candidate_reference_values(request, generated["manifest"], spec)

        async def validate_candidate(generated: dict) -> dict:
            return await self._validate_generated_candidate(request, contract, generated)

        prompt = contract.prompt(request, self.settings.allowed_dependencies)
        schema = contract.schema()
        reporter.emit(DevelopmentEvent("preparation", "completed"))
        build = await self.team.run(
            request=request,
            extension_id=extension_id,
            user_id=user_id,
            model=model,
            developer_context=prompt,
            developer_schema=schema,
            validate=validate_candidate,
            execute_tests=self._execute_candidate_tests,
            reference_values=reference_values,
            progress=progress,
        )
        generated = build["candidate"]
        candidate = Manifest.model_validate(generated["manifest"])
        record = await self._activate_build(build, candidate, user_id, reporter)
        return {
            "status": "active",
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
        }

    async def _candidate_reference_values(self, request: str, manifest: dict, spec: dict) -> dict:
        semantics = math_semantics(request, manifest)
        oracle = {"semantics": semantics, "values": {}}
        if semantics == "sympy":
            expressions = math_expressions(spec, manifest.get("example", {}))
            oracle = await self.sandbox.execute(
                None, manifest, "reference", {"expressions": expressions}
            )
        oracle["image_contract"] = image_contract(request, spec)
        return oracle

    async def _validate_generated_candidate(
        self, request: str, contract: GenerationContract, generated: dict
    ) -> dict:
        # Keep the persisted proposal consistent with the caller-owned values we actually test.
        if contract.overrides:
            generated["manifest"].update(contract.overrides)
        candidate = contract.validate_manifest(generated["manifest"])
        with tempfile.TemporaryDirectory(prefix="team-validate-") as temporary:
            directory = await asyncio.to_thread(Path(temporary).resolve)
            workspace = directory / "workspace"
            source = generated["source"]
            result = await self.validate_source(
                candidate, source, directory, validation_workspace=workspace
            )
            manifest = candidate.model_dump()
            validated = {"manifest": manifest, "source": source}
            if candidate.kind == "tool":
                oracle = await self._candidate_reference_values(request, manifest, {})
                smoke_result = verify_smoke_result(request, manifest, result, oracle)
                smoke_result.update(
                    await self._image_smoke_checks(request, manifest, source, result, workspace)
                )
                validated["smoke_result"] = smoke_result
            return validated

    async def _image_smoke_checks(
        self,
        request: str,
        manifest: dict,
        source: str,
        result: dict,
        workspace: Path,
    ) -> dict:
        image_checks: dict = {}
        path = next(
            (result[key] for key in ("file_path", "image_path", "path") if key in result), None
        )
        valid_image_path = isinstance(path, str) and Path(path).suffix.casefold() in IMAGE_SUFFIXES
        if valid_image_path:
            metadata = await self.sandbox.execute(
                None, manifest, "inspect_image", {"path": path}, validation_workspace=workspace
            )
            if not metadata["nonblank"]:
                raise BotError("Зображення порожнє: потрібен намальований вміст, а не лише файл.")
            image_checks["image"] = metadata
        if not random_image_request(request):
            return image_checks
        if not valid_image_path:
            raise BotError("Генератор має повертати шлях до зображення у FILESYSTEM_ROOT.")
        with tempfile.TemporaryDirectory(prefix="team-images-") as temporary:
            directory = Path(temporary)
            (directory / "extension.py").write_text(source)
            checks = await self.sandbox.execute(directory, manifest, "image_probe", {})
        if not checks["passed"]:
            raise BotError(checks["feedback"])
        image_checks["image_checks"] = checks
        return image_checks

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

    async def _execute_candidate_tests(self, generated: dict, tests: str) -> dict:
        """Execute the suite against a separate copy in the QA sandbox."""
        candidate = Manifest.model_validate(generated["manifest"])
        try:
            if len(tests.encode()) > 32000:
                raise BotError("QA-тести перевищують 32000 байтів.")
            try:
                ast.parse(tests)
            except SyntaxError as exc:
                return {
                    "passed": False,
                    "target": "qa",
                    "feedback": f"Некоректний Python tests.py: {exc.msg}, рядок {exc.lineno}",
                }
            with tempfile.TemporaryDirectory(prefix="team-qa-") as temporary:
                directory = Path(temporary)
                (directory / "extension.py").write_text(generated["source"])
                (directory / "tests.py").write_text(tests)
                return await self.sandbox.execute(directory, candidate.model_dump(), "test", {})
        except (BotError, ValueError, OSError) as exc:
            return {"passed": False, "target": "qa", "feedback": str(exc)[-4000:]}

    async def _activate_build(
        self, build: dict, candidate: Manifest, user_id: int, reporter: ProgressReporter
    ) -> ExtensionRecord:
        """Install the approved candidate and record the outcome on the same build."""
        build_id = build["team_run_id"]
        generated = build["candidate"]
        reporter.emit(DevelopmentEvent("activation", "started", build_id))
        try:
            record = await reporter.wait(
                self.install(candidate, generated["source"], user_id, tests=build["tests"]),
                DevelopmentEvent("activation", "running", build_id),
            )
        except asyncio.CancelledError:
            report = self.team.report(build_id, user_id)
            digest = hashlib.sha256(generated["source"].encode()).hexdigest()
            published = next(
                (
                    item
                    for item in self.records()
                    if item.manifest.id == candidate.id
                    and item.manifest.version == candidate.version
                    and item.digest == digest
                ),
                None,
            )
            if published is not None:
                await self._record_activation(report, published, generated, reporter)
            else:
                report.update(status="cancelled", stage="activation", error="Активацію скасовано.")
                await self.team.save(report)
                reporter.emit(DevelopmentEvent("activation", "cancelled", build_id))
            raise
        except (BotError, ValueError, OSError) as exc:
            report = self.team.report(build_id, user_id)
            report.update(status="failed", stage="activation", error=str(exc)[-2000:])
            await self.team.save(report)
            reporter.emit(DevelopmentEvent("activation", "failed", build_id))
            raise TeamFailure(report) from exc
        report = self.team.report(build_id, user_id)
        await self._record_activation(report, record, generated, reporter)
        return record

    async def _record_activation(
        self, report: dict, record: ExtensionRecord, generated: dict, reporter: ProgressReporter
    ) -> None:
        build_id = report["id"]
        report.update(
            status="active",
            stage="completed",
            version=record.manifest.version,
            candidate={**generated, "manifest": record.manifest.model_dump()},
        )
        await self.team.save(report)
        reporter.emit(
            DevelopmentEvent(
                "activation",
                "completed",
                build_id,
                detail=f"Активовано версію {record.manifest.version}.",
            )
        )
