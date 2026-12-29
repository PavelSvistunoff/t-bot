"""Persistent, bounded PM/Analyst/Developer/QA/Reviewer extension workflow."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from t_bot.build_reports import BuildReports
from t_bot.config import Settings
from t_bot.development_progress import DevelopmentEvent, ProgressCallback, ProgressReporter
from t_bot.development_supervisor import DevelopmentSupervisor
from t_bot.errors import BotError
from t_bot.extension_files import extension_directory
from t_bot.ollama import Ollama
from t_bot.qa_expectations import (
    audit_specification,
)
from t_bot.research_sources import (
    fallback_sources,
    refined_query,
    select_research_sources,
    source_matches_page,
)
from t_bot.spec_approval import SpecReview, pause_deadline
from t_bot.team_agents import RoleAgents
from t_bot.team_artifacts import ArtifactStore
from t_bot.team_review import ReviewCoordinator
from t_bot.team_role_runs import RoleRunner, RunJournal
from t_bot.team_rounds import DevelopmentRounds
from t_bot.team_stages import QA_SCHEMA as QA_SCHEMA
from t_bot.team_stages import SPEC_SCHEMA as SPEC_SCHEMA
from t_bot.team_stages import (
    QaAssessment,
    RoleStages,
    RoundPlan,
    RoundState,
)
from t_bot.tool_contract import validate_tool_contract
from t_bot.web_search import WebSearch
from t_bot.webpage import WebpageReader


def _read_developer_rules(override: Path | None) -> str:
    source = override if override is not None else files("t_bot").joinpath("developer_rules.md")
    try:
        if not source.is_file():
            raise FileNotFoundError
        with source.open("r", encoding="utf-8") as rules:
            text = rules.read(20_000)
    except (OSError, UnicodeError) as exc:
        raise BotError("Не вдалося прочитати правила Developer. Перевірте конфігурацію.") from exc
    if not text.strip():
        raise BotError("Файл правил Developer порожній.")
    return text


def _pipeline_error(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "Перевищено загальний час конвеєра."
    return str(exc)[-2000:] or type(exc).__name__


class TeamFailure(BotError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__(
            f"Конвеєр {report['id']} не завершив розширення: "
            f"{report.get('error', 'невідома помилка')}. "
            f"Артефакти збережено; /build {report['id']}"
        )


class ExtensionTeam:
    def __init__(self, settings: Settings, ollama: Ollama):
        self.settings = settings
        self.rounds = DevelopmentRounds(settings)
        self.roles = RoleAgents(ollama)
        self.web = WebSearch(settings.web_search_timeout_seconds, settings.web_search_max_results)
        self.webpages = WebpageReader(
            settings.webpage_timeout_seconds,
            settings.webpage_max_bytes,
            min(200_000, settings.webpage_max_chars * 10),
        )
        self.history = BuildReports(settings)
        self.directory = self.history.directory
        self.save = self.history.save
        self.report = self.history.report
        self.reports = self.history.reports
        self.recover = self.history.recover

    async def _search_research(self, query: str) -> dict:
        try:
            result = await asyncio.to_thread(
                self.web.search, query, min(3, self.settings.web_search_max_results)
            )
            return {**result, "query": query}
        except (BotError, OSError) as exc:
            return {"query": query, "error": str(exc)[:1000]}

    async def _read_research_sources(
        self,
        selected: list[dict],
        research: list[dict],
        record: Callable[[str, dict], Awaitable[None]],
    ) -> list[dict]:
        await record("ResearchSources", {"selected": selected})
        pages = []
        final_urls: set[str] = set()
        for result in selected:
            url = result["url"]
            try:
                document = await self.webpages.read(url)
                limit = self.settings.webpage_max_chars
                page = {**document, "text": document["text"][:limit]}
                if len(document["text"]) > limit:
                    page["truncated"] = True
                if not page.get("text", "").strip():
                    raise BotError("Сторінка не містить читабельного тексту.")
                if not source_matches_page(result, page, research):
                    raise BotError("Прочитаний текст не містить теми пошукового запиту.")
            except (BotError, OSError) as exc:
                await record("ReadWebpage", {"requested_url": url, "error": str(exc)[:1000]})
                continue
            if page["url"] in final_urls:
                await record("ReadWebpage", {"requested_url": url, "duplicate_url": page["url"]})
                continue
            final_urls.add(page["url"])
            pages.append({**page, "continuation": document["text"][limit:]})
            await record("ReadWebpage", {"requested_url": url, "page": page})
        return pages

    async def _research(
        self,
        request: str,
        queries: list[str],
        build_id: str,
        reporter: ProgressReporter,
        record: Callable[[str, dict], Awaitable[None]],
    ) -> tuple[list[dict], list[dict]]:
        """Gather relevant readable evidence, with at most one refined search round."""
        reporter.emit(DevelopmentEvent("research", "started", build_id))
        research = [await self._search_research(query) for query in dict.fromkeys(queries)]
        await record("WebSearch", {"research": research})
        selected = select_research_sources(research, request)
        pages = await self._read_research_sources(selected, research, record)
        attempts = len(selected)
        retry = refined_query(queries)
        if not pages and retry is not None:
            refined = {**await self._search_research(retry), "refined": True}
            research.append(refined)
            await record("WebSearch", {"research": [refined]})
            selected = fallback_sources(
                queries, [refined], request, {item["url"] for item in selected}
            )
            pages = await self._read_research_sources(selected, research, record)
            attempts += len(selected)
        reporter.emit(
            DevelopmentEvent(
                "research",
                "completed" if pages else "failed",
                build_id,
                detail=f"Прочитано сторінок: {len(pages)} із {attempts}.",
            )
        )
        if not pages:
            raise BotError(
                "Аналітик не зміг перевірити джерела через read_webpage: "
                "немає релевантних доступних сторінок із текстом."
            )
        return research, pages

    @asynccontextmanager
    async def _pipeline_deadline(
        self, report: dict, journal: RunJournal
    ) -> AsyncIterator[asyncio.Timeout]:
        """Enforce the shared deadline and persist the outcome of an interrupted build."""
        try:
            async with asyncio.timeout(self.settings.extension_team_timeout_seconds) as deadline:
                yield deadline
        except asyncio.CancelledError:
            await journal.checkpoint(
                status="cancelled", error="Конвеєр скасовано; поточні артефакти збережено."
            )
            journal.reporter.emit(DevelopmentEvent("pipeline", "cancelled", journal.build_id))
            raise
        except Exception as exc:
            await journal.checkpoint(status="failed", error=_pipeline_error(exc))
            journal.reporter.emit(
                DevelopmentEvent(
                    "pipeline",
                    "failed",
                    journal.build_id,
                    detail="Роботу зупинено; артефакти та причину збережено.",
                )
            )
            raise TeamFailure(report) from exc

    async def _approve_specification(
        self,
        state: RoundState,
        review_spec: SpecReview,
        deadline: asyncio.Timeout,
        user_id: int,
        developer_schema: dict,
        journal: RunJournal,
    ) -> dict:
        await journal.checkpoint(stage="UserApproval")
        with pause_deadline(deadline):
            approved = await review_spec(state.specification)
        self.settings.authorize(user_id)
        if "tool_contract" in state.specification and "tool_contract" not in approved:
            raise BotError("Погоджена редакція має зберігати контракт інструмента.")
        if "tool_contract" in approved:
            validate_tool_contract(approved["tool_contract"], developer_schema)
        if approved != state.specification:
            approved = await journal.record_specification(approved)
            state.apply_specification_revision(approved)
            state.candidate = {}
            state.feedback = await journal.publish("approval-feedback", {}, handoff="feedback")
        approved = await journal.publish(
            "approved-specification", approved, handoff="specification"
        )
        state.specification = approved
        await journal.record("UserApproval", {"approved": True, "specification": approved})
        return approved

    @staticmethod
    async def _load_round_inputs(state: RoundState, journal: RunJournal) -> None:
        state.specification = await journal.handoff("specification", state.specification)
        state.feedback = await journal.handoff("feedback", state.feedback)
        recovery = state.developer_recovery
        if recovery.rejected:
            state.candidate = {}
            rejected = await journal.handoff("developer-attempt", recovery.rejected)
            recovery.rejected = {key: rejected[key] for key in ("source", "manifest")}
        elif state.candidate:
            state.candidate = await journal.handoff("candidate", state.candidate)

    @staticmethod
    async def _load_qa_inputs(state: RoundState, journal: RunJournal) -> None:
        state.candidate = await journal.handoff("candidate", state.candidate)
        if state.tests:
            state.tests = (await journal.handoff("tests", {"tests": state.tests}))["tests"]

    @staticmethod
    async def _save_assessment(qa: QaAssessment, journal: RunJournal) -> QaAssessment:
        assessment = await journal.publish(
            "qa-assessment",
            {"execution": qa.execution, "image_contract": qa.image_contract, "triage": qa.triage},
            handoff="qa-assessment",
            inputs=("execution", "role:qa_triage"),
        )
        return QaAssessment(**assessment)

    async def _plan(
        self,
        stages: RoleStages,
        developer_context: str,
        developer_schema: dict,
        gather_evidence: Callable[[list[str]], Awaitable[tuple[list[dict], list[dict]]]],
        journal: RunJournal,
    ) -> dict:
        await journal.enter_stage(1)
        draft = await stages.draft_specification(developer_context, developer_schema)
        draft = await journal.publish(
            "specification-draft", draft, handoff="draft", inputs=("role:pm_draft",)
        )
        await journal.enter_stage(2)
        analysis = await stages.research_specification(
            await journal.handoff("draft", draft), gather_evidence
        )
        await journal.enter_stage(3)
        final = await stages.finalize_specification(
            await journal.handoff("draft", draft),
            await journal.handoff("role:analyst_revision", analysis),
        )
        return await journal.record_specification(final)

    async def _write_code(
        self,
        state: RoundState,
        plan: RoundPlan,
        stages: RoleStages,
        developer_context: str,
        developer_schema: dict,
        clean_code: str,
        validate: Callable[[dict], Awaitable[dict]],
        journal: RunJournal,
        supervisor: DevelopmentSupervisor,
    ) -> bool:
        if state.target != "developer":
            return True
        await journal.enter_stage(4)
        proposal = await stages.propose_candidate(
            state,
            developer_context,
            developer_schema,
            clean_code,
            preferred_model=plan.preferred_model,
        )
        return await self.rounds.validate_developer_proposal(
            state, proposal, validate, journal, supervisor=supervisor, round_number=plan.number
        )

    async def run(
        self,
        *,
        request: str,
        extension_id: str,
        user_id: int,
        model: str,
        developer_context: str,
        regression_tests: str = "",
        initial_candidate: dict | None = None,
        developer_schema: dict,
        kind: str = "tool",
        validate: Callable[[dict], Awaitable[dict]],
        execute_tests: Callable[[dict, str], Awaitable[dict]],
        progress: ProgressCallback | None = None,
        review_spec: SpecReview | None = None,
        approved_context: Callable[[], str] | None = None,
        reference_values: Callable[[dict, str, dict], Awaitable[dict]] | None = None,
    ) -> dict:
        self.settings.authorize(user_id)
        report: dict = {
            "id": uuid4().hex,
            "extension_id": extension_id,
            "user_id": user_id,
            "request": request,
            "status": "running",
            "stage": "PM",
            "events": [],
            "calls": 0,
        }
        await self.save(report)
        reporter = ProgressReporter(progress)
        reporter.emit(DevelopmentEvent("pipeline", "started", report["id"]))

        journal = RunJournal(
            report,
            reporter,
            self.save,
            ArtifactStore(extension_directory(self.settings.extensions_dir, extension_id)),
        )
        record = journal.record
        role_runner = RoleRunner(self.roles, self.settings, model, journal)
        ask_role = role_runner.ask

        supervisor = DevelopmentSupervisor(
            self.settings.extension_team_stagnation_limit,
            self.settings.extension_team_no_progress_limit,
        )
        reviewer = ReviewCoordinator(request, supervisor, role_runner, journal)

        async def check_specification(specification: dict) -> None:
            await self.rounds.check_revised_specification(
                request, specification, reference_values, journal
            )

        async def execute_qa_suite(state: RoundState) -> tuple[dict, dict]:
            return await self.rounds.execute_qa_suite(request, state, execute_tests, journal)

        async def gather_evidence(queries: list[str]) -> tuple[list[dict], list[dict]]:
            research, pages = await self._research(request, queries, report["id"], reporter, record)
            evidence = await journal.publish(
                "research-evidence",
                {"research": research, "pages": pages},
                handoff="research",
                inputs=("role:analyst_plan",),
            )
            return evidence["research"], evidence["pages"]

        async with self._pipeline_deadline(report, journal) as deadline:
            if initial_candidate is not None:
                await journal.publish("installed", initial_candidate, handoff="installed")
            original = await journal.publish(
                "request",
                {
                    "request": request,
                    "extension_id": extension_id,
                    "kind": kind,
                    "developer_context": developer_context,
                    **({"tests": regression_tests} if regression_tests else {}),
                    "schema": developer_schema,
                },
                handoff="request",
            )
            stages = RoleStages(
                original["request"],
                ask_role,
                kind=kind,
                read_artifact=journal.handoff,
                regression_tests=original.get("tests", ""),
            )
            developer_context = original["developer_context"]
            clean_code = await asyncio.to_thread(
                _read_developer_rules, self.settings.extension_developer_rules_file
            )
            final_spec = await self._plan(
                stages, developer_context, developer_schema, gather_evidence, journal
            )
            specification_audit = audit_specification(request, final_spec)
            specification_audit = await journal.publish(
                "specification-audit", specification_audit, inputs=("specification",)
            )
            await record("SpecificationAudit", specification_audit)
            state = RoundState.from_specification_audit(final_spec, specification_audit)
            state.feedback = await journal.publish(
                "initial-feedback", state.feedback, handoff="feedback", inputs=("specification",)
            )
            needs_approval = True
            async for round_plan in self.rounds.round_schedule(state, role_runner, journal):
                await self._load_round_inputs(state, journal)
                if state.target == "pm":
                    specification = await stages.revise_specification(
                        state.specification, state.feedback, check_specification
                    )
                    specification = await journal.record_specification(specification)
                    state.apply_specification_revision(specification)
                    needs_approval = True

                if review_spec and needs_approval:
                    approved_spec = await self._approve_specification(
                        state, review_spec, deadline, user_id, developer_schema, journal
                    )
                    request = approved_spec["objective"]
                    # Keep the original user's intent alongside the approved, editable spec.
                    stages = RoleStages(
                        report["request"],
                        ask_role,
                        kind=kind,
                        read_artifact=journal.handoff,
                        regression_tests=original.get("tests", ""),
                    )
                    stages.set_developer_schema(developer_schema)
                    reviewer = ReviewCoordinator(
                        report["request"], supervisor, role_runner, journal
                    )
                    developer_context = (
                        approved_context() if approved_context else developer_context
                    )
                    needs_approval = False

                if not await self._write_code(
                    state,
                    round_plan,
                    stages,
                    developer_context,
                    developer_schema,
                    clean_code,
                    validate,
                    journal,
                    supervisor,
                ):
                    continue

                await journal.enter_stage(5)
                await self._load_qa_inputs(state, journal)
                qa = await stages.assess_qa(
                    state,
                    execute_qa_suite,
                    reuse_tests=round_plan.reuse_tests,
                    preferred_model=round_plan.qa_model,
                    failed_triage_model=round_plan.qa_triage_model,
                )
                await journal.enter_stage(6)
                qa = await self._save_assessment(qa, journal)
                approved = await self.rounds.complete_qa_round(
                    state, qa, round_plan.number, supervisor, reviewer, journal
                )
                if approved is not None:
                    return approved
            raise BotError("Вичерпано раунди доопрацювання; QA або reviewer не підтвердили якість.")
