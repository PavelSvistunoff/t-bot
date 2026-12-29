import asyncio
import copy
import hashlib
import json
from collections.abc import Awaitable, Callable

from t_bot.config import Settings
from t_bot.developer_recovery import syntax_repair_context
from t_bot.development_progress import DevelopmentEvent, ProgressReporter
from t_bot.errors import BotError, QaRepairConflict
from t_bot.team_agents import RoleAgents, role_instruction
from t_bot.team_artifacts import ArtifactError, ArtifactRef, ArtifactStore
from t_bot.team_evidence import EvidenceError

_ROLE_INPUTS = {
    "pm_draft": ("request",),
    "analyst_plan": ("request", "role:pm_draft"),
    "analyst_revision": ("request", "role:pm_draft", "role:analyst_plan", "research"),
    "pm_final": ("request", "role:pm_draft", "role:analyst_revision"),
    "pm_contract": ("request", "role:pm_final"),
    "pm_revision": ("request", "specification", "feedback"),
    "developer": ("request", "specification", "feedback", "developer-attempt"),
    "qa_write": ("request", "specification", "candidate", "feedback", "tests"),
    "qa_triage": ("request", "specification", "candidate", "tests", "execution"),
    "reviewer": ("request", "specification", "candidate"),
    "supervisor": ("request", "specification", "candidate", "execution"),
}


def _decision_detail(result: dict) -> str:
    if "decision" in result:
        return {
            "approve": "Схвалено.",
            "developer": "Потрібні правки Developer.",
            "qa": "Потрібні правки QA.",
            "pm": "Потрібне уточнення ТЗ від PM.",
        }.get(result["decision"], "")
    if "action" in result:
        return "Наступна дія: " + result["action"] + "."
    return ""


def _retry_feedback(
    errors: list[str], context: str, retry_context: Callable[[], str] | None, rejected_source: str
) -> str:
    if not errors:
        return ""
    feedback = "\nPREVIOUS ATTEMPT FAILED; FIX THIS ERROR:\n" + errors[-1]
    if retry_context is not None:
        feedback += retry_context()
    if rejected_source and len(context) + len(feedback) + len(rejected_source) <= 120_000:
        feedback += rejected_source
    return feedback


def _role_context(role: str, context: str, files: dict[str, str]) -> str:
    """Доповнити вхід ролі актуальними файлами, яких ще немає в її завданні."""
    if not files:
        return context
    try:
        data, end = json.JSONDecoder().raw_decode(context)
    except ValueError:
        data, end = None, 0
    missing = {}
    for name, text in files.items():
        if role == "Reviewer" and name == "tests.py":
            continue
        value = json.loads(text) if name.endswith(".json") else text
        if text in context or json.dumps(value, ensure_ascii=False) in context:
            continue
        missing[name] = value
    if not missing:
        return context
    if isinstance(data, dict):
        data["working_copy"] = missing
        return json.dumps(data, ensure_ascii=False) + context[end:]
    return context + "".join(f"\nWORKING COPY {name}:\n{files[name]}" for name in missing)


class RunJournal:
    """Report writes that must happen before starting or after finishing a role call."""

    def __init__(
        self,
        report: dict,
        reporter: ProgressReporter,
        save: Callable[[dict], Awaitable[None]],
        artifacts: ArtifactStore | None = None,
    ):
        self._report = report
        self.reporter = reporter
        self._save = save
        self._milestone = 0
        self._artifacts = artifacts

    @property
    def build_id(self) -> str:
        return self._report["id"]

    @property
    def progress(self) -> dict | None:
        return self._report.get("progress")

    @property
    def milestone(self) -> int:
        return self._milestone

    @property
    def last_valid_candidate(self) -> dict | None:
        return self._report.get("last_valid_candidate")

    async def advance_progress(self, level: int, stage: str) -> None:
        if level <= self._milestone:
            return
        self._milestone = level
        progress = {"milestone": level, "stage": stage}
        await self.record("Milestone", progress, report_fields={"progress": progress})

    @property
    def role_calls(self) -> int:
        return self._report["calls"]

    def emit_rework(self, round_number: int, target_label: str) -> None:
        self.reporter.emit(
            DevelopmentEvent(
                "rework",
                "rework",
                self.build_id,
                detail=f"Передано {target_label}. Раунд {round_number}.",
            )
        )

    async def record_rework(
        self, target: str, feedback: dict, round_number: int, *, label: str
    ) -> dict:
        feedback = await self.publish("rework-feedback", feedback, handoff="feedback")
        await self.record("Rework", {"target": target, "round": round_number, "feedback": feedback})
        self.emit_rework(round_number, label)
        return feedback

    async def reserve_role_call(self, role: str, max_calls: int) -> None:
        if self._report["calls"] >= max_calls:
            raise BotError("Вичерпано бюджет викликів команди.")
        self._report["calls"] += 1
        self._report["stage"] = role
        await self._save(self._report)

    def _heads(self) -> dict[str, ArtifactRef]:
        return self._report.setdefault("artifact_heads", {})

    def _dependencies(self, names: tuple[str, ...]) -> dict[str, str]:
        heads = self._heads()
        return {name: heads[name]["id"] for name in names if name in heads}

    async def working_copy(self) -> dict[str, str]:
        if self._artifacts is None:
            return {}
        files = await self._artifacts.working_copy()
        if "specification" in self._heads():
            spec = await self.handoff("specification", {})
            files["specification.json"] = json.dumps(spec, ensure_ascii=False)
        return files

    async def publish(
        self,
        kind: str,
        payload: dict,
        *,
        handoff: str | None = None,
        inputs: tuple[str, ...] = (),
    ) -> dict:
        """Опублікувати файли й передати перевірений результат наступному етапу."""
        if self._artifacts is None:
            return payload
        # Лише хост переносить пропозиції в робочі файли після обробки відповіді.
        if (
            handoff
            and handoff.startswith(("role:", "role-proposal:"))
            and (
                "manifest" in payload
                or isinstance(payload.get("source"), str)
                or isinstance(payload.get("tests"), str)
            )
        ):
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            receipt = {"response_sha256": hashlib.sha256(encoded).hexdigest()}
            await self._publish_files(kind, receipt, handoff, inputs)
            return json.loads(encoded)
        return await self._publish_files(kind, payload, handoff, inputs)

    async def _publish_files(
        self, kind: str, payload: dict, handoff: str | None, inputs: tuple[str, ...]
    ) -> dict:
        assert self._artifacts is not None
        reference = await self._artifacts.publish(kind, payload, inputs=self._dependencies(inputs))
        loaded = await self._artifacts.load(reference)
        if handoff is not None:
            self._heads()[handoff] = reference
        await self._save(self._report)
        return loaded

    async def handoff(self, name: str, fallback: dict) -> dict:
        if self._artifacts is None:
            return fallback
        reference = self._heads().get(name)
        if reference is None:
            raise ArtifactError(f"Відсутній артефакт етапу: {name}.")
        return await self._artifacts.load(reference)

    async def require_tested_handoff(self, outcome: dict) -> None:
        """Do not approve a different version than the one actually tested."""
        if self._artifacts is None:
            return
        execution = self._heads().get("execution")
        expected = self._dependencies(("specification", "candidate", "tests"))
        if len(expected) != 3 or execution is None or execution["inputs"] != expected:
            raise ArtifactError("QA перевіряв іншу версію ТЗ, коду або тестів.")
        if outcome.get("passed") is not True or await self._artifacts.load(execution) != outcome:
            raise ArtifactError("Результат QA не відповідає перевіреному артефакту.")

    async def record_specification(self, specification: dict) -> dict:
        specification = await self.publish(
            "specification",
            specification,
            handoff="specification",
            inputs=("role:pm_final", "role:pm_revision", "role:pm_contract"),
        )
        self._report["final_spec"] = specification
        self._report.setdefault("spec_revisions", []).append(copy.deepcopy(specification))
        await self._save(self._report)
        return specification

    async def checkpoint(self, **fields: object) -> None:
        self._report.update(fields)
        await self._save(self._report)

    async def record(self, stage: str, data: dict, *, report_fields: dict | None = None) -> None:
        if report_fields is not None:
            self._report.update(report_fields)
        self._report["stage"] = stage
        self._report["events"].append({"stage": stage, "data": data})
        await self._save(self._report)


class RoleRunner:
    """Run one role with the team's call budget, timeout and fallback policy."""

    def __init__(
        self, roles: RoleAgents, settings: Settings, default_model: str, journal: RunJournal
    ):
        self.roles = roles
        self.settings = settings
        self.default_model = default_model
        self.journal = journal

    def _model_candidates(self, primary: str) -> list[str]:
        return list(
            dict.fromkeys(
                [
                    primary,
                    *self.settings.extension_team_fallback_models,
                    *([self.default_model] if primary != self.default_model else []),
                ]
            )
        )

    async def _discover_alternatives(self) -> list[str]:
        try:
            available = await self.roles.ollama.models()
        except BotError:
            return []  # Discovery failure does not prevent retrying the primary model.
        alternatives = [
            name for name in available if name != self.default_model and "embedding" not in name
        ]
        return sorted(alternatives, key=lambda name: ("coder" not in name.casefold(), name))

    def first_configured_fallback(self) -> str | None:
        return next(
            (
                name
                for name in self.settings.extension_team_fallback_models
                if name != self.default_model
            ),
            None,
        )

    def qa_repair_model(self, repair_number: int) -> str | None:
        """Use another configured model when QA rework, not JSON parsing, is stuck."""
        alternatives = list(
            dict.fromkeys(
                model
                for model in self.settings.extension_team_fallback_models
                if model != self.default_model
            )
        )
        if not alternatives:
            return None
        choices = [*alternatives, self.default_model]
        return choices[(repair_number - 1) % len(choices)]

    async def reviewer_repair_model(self) -> str:
        fallback = self.first_configured_fallback()
        if fallback is not None:
            return fallback
        alternatives = await self._discover_alternatives()
        return alternatives[0] if alternatives else self.default_model

    async def ask(
        self,
        role: str,
        context: str,
        schema: dict,
        phase: str,
        check: Callable[[dict], Awaitable[None]] | None = None,
        preferred_model: str | None = None,
        retry_context: Callable[[], str] | None = None,
        max_attempts: int | None = None,
    ) -> dict:
        errors: list[str] = []
        rejected_source = ""
        failure_type: type[BotError] = BotError
        failure_counts: dict[str, int] = {}
        attempts = (
            min(self.settings.extension_team_stage_attempts, 3)
            if role == "Supervisor"
            else self.settings.extension_team_stage_attempts
        )
        if max_attempts is not None:
            attempts = min(attempts, max_attempts)
        primary = preferred_model or self.default_model
        models = self._model_candidates(primary)
        for attempt in range(attempts):
            selected = models[min(attempt, len(models) - 1)]
            await self.journal.reserve_role_call(role, self.settings.extension_team_max_calls)
            event = DevelopmentEvent(
                phase,
                "started",
                self.journal.build_id,
                selected,
                attempt + 1,
                attempts,
            )
            self.journal.reporter.emit(event)
            retry_feedback = _retry_feedback(errors, context, retry_context, rejected_source)
            inputs = await self.journal.publish(
                f"{phase}-input",
                {
                    "role": role,
                    "model": selected,
                    "attempt": attempt + 1,
                    "context": context + retry_feedback,
                    "instruction": role_instruction(role),
                    "schema": schema,
                },
                handoff=f"role-input:{phase}",
                inputs=_ROLE_INPUTS.get(phase, ("request", "specification")),
            )
            working_copy = await self.journal.working_copy()
            try:
                async with asyncio.timeout(self.settings.model_timeout_seconds):
                    result = await self.journal.reporter.wait(
                        self.roles.ask(
                            inputs["role"],
                            inputs["model"],
                            _role_context(role, inputs["context"], working_copy),
                            inputs["schema"],
                        ),
                        event,
                    )
                if await self.journal.working_copy() != working_copy:
                    raise ArtifactError("Робоча копія змінилася під час виконання ролі.")
                result = await self.journal.publish(
                    f"{phase}-proposal",
                    result,
                    handoff=f"role-proposal:{phase}",
                    inputs=(f"role-input:{phase}",),
                )
                await self.journal.record(role, {"model": selected, "output": result})
                if check is not None:
                    await check(result)
                if phase == "analyst_revision":
                    await self.journal.record(
                        "AnalystEvidence",
                        {
                            "source_checks": result["source_checks"],
                            **(
                                {"unconfirmed_source_checks": result["unconfirmed_source_checks"]}
                                if "unconfirmed_source_checks" in result
                                else {}
                            ),
                        },
                    )
                result = await self.journal.publish(
                    f"{phase}-output",
                    result,
                    handoff=f"role:{phase}",
                    inputs=(f"role-proposal:{phase}",),
                )
                self.journal.reporter.emit(
                    DevelopmentEvent(
                        phase, "completed", self.journal.build_id, detail=_decision_detail(result)
                    )
                )
                return result
            except ArtifactError:
                raise
            except (BotError, ValueError, TimeoutError) as exc:
                self.journal.reporter.emit(
                    DevelopmentEvent(
                        phase,
                        "failed",
                        self.journal.build_id,
                        selected,
                        attempt + 1,
                        attempts,
                        "Причину збережено у звіті конвеєра.",
                    )
                )
                errors.append(str(exc)[:1000] or type(exc).__name__)
                if role == "Developer":
                    rejected_source = (
                        syntax_repair_context(getattr(exc, "response", ""), errors[-1])
                        or rejected_source
                    )
                failure_type = QaRepairConflict if isinstance(exc, QaRepairConflict) else BotError
                await self.journal.record(
                    role,
                    {
                        "attempt": attempt + 1,
                        "error": errors[-1],
                        "response": getattr(exc, "response", ""),
                    },
                )
                await self.journal.publish(
                    f"{phase}-rejected",
                    {"error": errors[-1], "response": getattr(exc, "response", "")},
                    inputs=(f"role-input:{phase}",),
                )
                failure_key = exc.failure_kind if isinstance(exc, EvidenceError) else errors[-1]
                failure_counts[failure_key] = failure_counts.get(failure_key, 0) + 1
                if check is not None and failure_counts[failure_key] >= 3:
                    await self.journal.record(
                        "RoleStagnation",
                        {
                            "role": role,
                            "failure_kind": failure_key,
                            "attempts": attempt + 1,
                        },
                    )
                    raise failure_type(
                        f"{role}: зациклення перевірки відповіді; три повторні відмови "
                        f"({failure_key}). Поточні артефакти та звіт збережено."
                    ) from exc
                if len(models) == 1 and attempt + 1 < attempts:
                    models.extend(await self._discover_alternatives())
        raise failure_type(f"{role}: усі спроби завершилися помилкою. {errors[-1]}")
