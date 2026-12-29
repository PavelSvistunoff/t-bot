"""Candidate validation, QA feedback, review and bounded recovery rounds."""

import copy
import json
from collections.abc import AsyncIterator, Awaitable, Callable

from t_bot.code_quality import QUALITY_RULES, review_signals
from t_bot.config import Settings
from t_bot.development_progress import DevelopmentEvent
from t_bot.development_supervisor import DevelopmentSupervisor
from t_bot.errors import BotError, ManifestValidationError
from t_bot.image_quality import (
    image_contract,
    image_review_schema,
    validate_size_claims,
)
from t_bot.qa_expectations import (
    artifact_fingerprint,
    audit_specification,
)
from t_bot.team_artifacts import ArtifactError
from t_bot.team_review import ReviewCoordinator
from t_bot.team_role_runs import RoleRunner, RunJournal
from t_bot.team_stages import (
    CODE_REVIEW_SCHEMA,
    QaAssessment,
    RoundPlan,
    RoundState,
)
from t_bot.tool_contract import ContractMismatch, check_candidate_contract

_REWORK_LABELS = {"qa": "QA", "pm": "PM", "developer": "Developer"}


class DevelopmentRounds:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def validate_developer_proposal(
        self,
        state: RoundState,
        proposal: dict,
        validate: Callable[[dict], Awaitable[dict]],
        journal: RunJournal,
        *,
        supervisor: DevelopmentSupervisor,
        round_number: int,
    ) -> bool:
        """Store the attempt separately; restore the last valid candidate on rejection."""
        proposal = await journal.publish(
            "developer-candidate",
            proposal,
            handoff="developer-attempt",
            inputs=("specification", "role:developer"),
        )
        await journal.checkpoint(attempt_candidate=proposal)
        journal.reporter.emit(DevelopmentEvent("validation", "started", journal.build_id))
        try:
            check_candidate_contract(state.specification, proposal)
            state.candidate = await validate(proposal)
            check_candidate_contract(state.specification, state.candidate)
            state.candidate = await journal.publish(
                "validated-candidate",
                state.candidate,
                handoff="candidate",
                inputs=("developer-attempt", "specification"),
            )
            state.last_valid_candidate = copy.deepcopy(state.candidate)
            state.developer_recovery.clear_candidate()
            await journal.checkpoint(
                last_valid_candidate=state.last_valid_candidate,
                candidate=copy.deepcopy(state.candidate),
            )
            await journal.record(
                "Validation",
                {"passed": True, "smoke_result": state.candidate.get("smoke_result")},
            )
            await journal.advance_progress(1, "candidate_validated")
            journal.reporter.emit(DevelopmentEvent("validation", "completed", journal.build_id))
        except ArtifactError:
            raise
        except (BotError, ValueError, OSError) as exc:
            state.candidate = copy.deepcopy(state.last_valid_candidate)
            state.feedback = {"validation_error": str(exc)[-3000:]}
            state.developer_recovery.remember(
                proposal,
                state.feedback["validation_error"],
                patch_allowed=not isinstance(exc, (ContractMismatch, ManifestValidationError)),
            )
            if isinstance(exc, ContractMismatch):
                state.feedback["target"] = "developer"
            state.feedback = await journal.publish(
                "validation-failure",
                state.feedback,
                handoff="feedback",
                inputs=("developer-attempt",),
            )
            await journal.record(
                "Validation",
                state.feedback,
                report_fields={"candidate": state.candidate or proposal},
            )
            target = await self._choose_rework_route(
                supervisor,
                journal,
                state.feedback,
                "developer",
                candidate=proposal,
                phase="validation",
            )
            state.target = "pm" if target == "qa" else target
            journal.reporter.emit(DevelopmentEvent("validation", "failed", journal.build_id))
            journal.emit_rework(round_number, "PM" if state.target == "pm" else "Developer")
            return False
        return True

    async def _approve_candidate(
        self,
        state: RoundState,
        qa: QaAssessment,
        review: dict,
        journal: RunJournal,
    ) -> dict:
        """Record approval without installing or activating the candidate."""
        await journal.require_tested_handoff(qa.execution)
        state.candidate = await journal.handoff("candidate", state.candidate)
        state.tests = (await journal.handoff("tests", {"tests": state.tests}))["tests"]
        await journal.record(
            "SupervisorDecision",
            {
                "mode": "python",
                "action": "activate",
                "reason": "Тести пройшли; QA та Reviewer схвалили результат.",
                "tests_run": qa.execution["tests_run"],
            },
        )
        await journal.publish(
            "build-approval",
            {"decision": "approved", "tests_run": qa.execution["tests_run"]},
            handoff="approval",
            inputs=("specification", "candidate", "tests", "execution", "qa-assessment", "review"),
        )
        await journal.checkpoint(
            status="approved", stage="completed", candidate=state.candidate, tests=state.tests
        )
        return {
            "candidate": state.candidate,
            "tests": state.tests,
            "team_run_id": journal.build_id,
            "qa": qa.execution,
            "review": review,
            "qa_triage": qa.triage,
        }

    async def _choose_rework_route(
        self,
        supervisor: DevelopmentSupervisor,
        journal: RunJournal,
        evidence: dict,
        proposed: str,
        *,
        candidate: dict | None = None,
        tests: str = "",
        phase: str = "",
    ) -> str:
        state = (
            {"phase": phase, **artifact_fingerprint(candidate, tests)}
            if candidate is not None
            else None
        )
        escalation = supervisor.observe_rework(evidence, proposed, state, journal.milestone)
        if escalation is None:
            return proposed
        if escalation["stage"] == "NoProgress":
            await journal.record("NoProgress", escalation)
            raise BotError(
                "Немає прогресу між версіями коду та тестів: "
                f"{escalation['failed_rounds']} раундів без нового контрольного етапу. "
                "Supervisor зупинив роботу; артефакти збережено."
            )
        await journal.record("Stagnation", escalation)
        if escalation["stop"]:
            artifacts = (
                "Останній валідний кандидат і всі спроби збережено."
                if journal.last_valid_candidate
                else "Кандидата ще не створено; ТЗ і всі спроби збережено."
            )
            raise BotError(
                "Зациклення: повторюються однакові помилки після доопрацювань. " + artifacts
            )
        if evidence.get("target") in {"qa", "developer"}:
            return proposed
        return escalation["target"]

    async def check_revised_specification(
        self,
        request: str,
        specification: dict,
        reference_values: Callable[[dict, str, dict], Awaitable[dict]] | None,
        journal: RunJournal,
    ) -> None:
        current_candidate = journal.last_valid_candidate
        oracle = (
            await reference_values(current_candidate, "", specification)
            if reference_values is not None and current_candidate
            else {}
        )
        audit = audit_specification(
            request,
            specification,
            semantics=oracle.get("semantics"),
            references=oracle.get("values"),
        )
        await journal.record("SpecificationAudit", audit)
        if not audit["passed"]:
            raise BotError(
                "ТЗ не виправлено. Змініть конкретні пункти з corrections, "
                "не додавайте протилежні твердження в інші розділи. "
                + json.dumps(audit, ensure_ascii=False)
            )

    async def execute_qa_suite(
        self,
        request: str,
        state: RoundState,
        execute_tests: Callable[[dict, str], Awaitable[dict]],
        journal: RunJournal,
    ) -> tuple[dict, dict]:
        state.specification = await journal.handoff("specification", state.specification)
        state.candidate = await journal.handoff("candidate", state.candidate)
        suite = await journal.publish(
            "qa-suite",
            {"tests": state.tests},
            handoff="tests",
            inputs=("specification", "role:qa_write"),
        )
        state.tests = suite["tests"]
        await journal.enter_stage(6)
        await journal.checkpoint(candidate=state.candidate, tests=state.tests)
        contract = image_contract(request, state.specification)
        journal.reporter.emit(DevelopmentEvent("qa_execute", "started", journal.build_id))
        execution = await execute_tests(state.candidate, state.tests)
        execution = await journal.publish(
            "qa-execution",
            execution,
            handoff="execution",
            inputs=("specification", "candidate", "tests"),
        )
        await journal.record("QAExecution", execution)
        if execution.get("tests_run", 0) > 0:
            await journal.advance_progress(2, "tests_executed")
        if execution.get("passed"):
            await journal.advance_progress(3, "tests_passed")
        journal.reporter.emit(
            DevelopmentEvent(
                "qa_execute",
                "completed" if execution.get("passed") else "failed",
                journal.build_id,
                detail=f"Виконано тестів: {execution.get('tests_run', 0)}.",
            )
        )
        return execution, contract

    async def _review_candidate_code(
        self, reviewer: ReviewCoordinator, state: RoundState, qa: QaAssessment, triage: dict
    ) -> tuple[dict, str | None]:
        contract = qa.image_contract

        async def check_code_review(review: dict) -> None:
            if contract["enabled"]:
                validate_size_claims(review, contract)

        return await reviewer.review(
            {
                "spec": state.specification,
                "quality_rules": QUALITY_RULES,
                "review_signals": review_signals(state.candidate["source"]),
                "implementation": {
                    "manifest": state.candidate["manifest"],
                    "source": state.candidate["source"],
                },
                "image_contract": {"geometry_facts": contract["geometry_facts"]},
                "instruction": "Review ONLY Developer source and manifest "
                "against the task "
                "and Clean Code. Verify review_signals against actual source. Check avoidable "
                "complexity and precision loss. Reject only concrete defects with evidence "
                "and explain a simpler correction. Test design, assertions and coverage "
                "belong to QA. "
                "Do not request test changes or infer anything about unseen tests.",
            },
            image_review_schema(CODE_REVIEW_SCHEMA) if contract["enabled"] else CODE_REVIEW_SCHEMA,
            "reviewer",
            check_code_review,
            supervision_context={"test_results": qa.execution, "qa_triage": triage},
        )

    async def _start_recovery_round(
        self, state: RoundState, ordinary_rounds: int, journal: RunJournal
    ) -> bool:
        remaining_calls = self.settings.extension_team_max_calls - journal.role_calls
        if not state.can_start_recovery(remaining_calls):
            return False
        await journal.record("Recovery", {"after_round": ordinary_rounds, "target": "developer"})
        journal.reporter.emit(
            DevelopmentEvent(
                "recovery",
                "rework",
                journal.build_id,
                detail="Developer продовжить роботу з поточним кодом та результатом QA.",
            )
        )
        state.resume_candidate()
        state.feedback = await journal.publish(
            "recovery-feedback", state.feedback, handoff="feedback", inputs=("execution",)
        )
        return True

    async def complete_qa_round(
        self,
        state: RoundState,
        qa: QaAssessment,
        round_number: int,
        supervisor: DevelopmentSupervisor,
        reviewer: ReviewCoordinator,
        journal: RunJournal,
    ) -> dict | None:
        triage = qa.triage
        execution = qa.execution
        if qa.target == "infrastructure":
            raise BotError(
                "Середовище QA недоступне; кандидат і тести збережені. "
                + str(execution.get("feedback", ""))[:500]
            )
        if triage is None or not qa.approved:
            # Routing evidence is the actual execution; model commentary is feedback.
            state.target = await self._choose_rework_route(
                supervisor,
                journal,
                execution,
                qa.target,
                candidate=state.candidate,
                tests=state.tests,
                phase="qa_execution",
            )
            state.feedback = qa.feedback
            state.feedback = await journal.record_rework(
                state.target, state.feedback, round_number, label=qa.rework_label(state.target)
            )
            return None

        state.specification = await journal.handoff("specification", state.specification)
        state.candidate = await journal.handoff("candidate", state.candidate)
        review, review_route = await self._review_candidate_code(reviewer, state, qa, triage)
        review = await journal.publish(
            "code-review", review, handoff="review", inputs=("specification", "candidate")
        )
        state.feedback = {**qa.feedback, "review": review}
        if supervisor.may_activate(execution, triage, review):
            return await self._approve_candidate(state, qa, review, journal)

        # Only a passing execution and approved QA can reach code review.
        proposed = review["decision"]
        state.target = await self._choose_rework_route(
            supervisor,
            journal,
            execution,
            review_route or ("developer" if proposed == "approve" else proposed),
            candidate=state.candidate,
            tests=state.tests,
            phase="code_review",
        )
        state.feedback = await journal.record_rework(
            state.target, state.feedback, round_number, label=_REWORK_LABELS[state.target]
        )
        return None

    async def round_schedule(
        self, state: RoundState, role_runner: RoleRunner, journal: RunJournal
    ) -> AsyncIterator[RoundPlan]:
        ordinary_rounds = self.settings.extension_team_max_rounds
        recovery_enabled = self.settings.extension_team_recovery_enabled
        qa_repairs = 0
        developer_repairs = 0
        for number in range(1, ordinary_rounds + 1):
            qa_model = None
            if state.target == "qa":
                qa_repairs += 1
                qa_model = role_runner.qa_repair_model(qa_repairs)
            developer_model = None
            if state.target == "developer" and getattr(state, "developer_recovery", None):
                if state.developer_recovery.rejected:
                    developer_repairs += 1
                    developer_model = role_runner.qa_repair_model(developer_repairs)
            yield RoundPlan(
                number,
                preferred_model=developer_model,
                qa_model=qa_model,
                qa_triage_model=role_runner.qa_repair_model(qa_repairs + 1),
            )
        if recovery_enabled and await self._start_recovery_round(state, ordinary_rounds, journal):
            yield RoundPlan(
                ordinary_rounds + 1,
                reuse_tests=True,
                preferred_model=role_runner.first_configured_fallback(),
            )
