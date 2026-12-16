import json
from collections.abc import Awaitable, Callable

from t_bot.development_supervisor import SUPERVISOR_SCHEMA, DevelopmentSupervisor, validate_advice
from t_bot.errors import BotError
from t_bot.team_evidence import evidence_examples, validate_review_justifications
from t_bot.team_role_runs import RoleRunner, RunJournal


def _reviewer_repair_context(context: dict, evidence: list[dict]) -> dict:
    """Return only code-review evidence, not QA results or reviewer arbitration internals."""
    code_evidence = [
        item
        for item in evidence
        if any(
            item["pointer"].startswith(prefix)
            for prefix in (
                "/implementation",
                "/manifest",
                "/spec",
                "/user_request",
                "/image_contract",
            )
        )
    ]
    return {
        **context,
        "supervisor_feedback": {"action": "reviewer", "code_evidence": code_evidence},
        "instruction": "Reconsider the disputed CODE findings against request/spec. "
        "Review only Developer code. Tests and their quality are QA's responsibility.",
    }


class ReviewCoordinator:
    """Validate review evidence and arbitrate disputes before the caller can approve."""

    def __init__(
        self,
        request: str,
        supervisor: DevelopmentSupervisor,
        roles: RoleRunner,
        journal: RunJournal,
    ):
        self._request = request
        self._supervisor = supervisor
        self._roles = roles
        self._journal = journal

    async def _verify_review(
        self,
        review: dict,
        context: dict,
        phase: str,
        check: Callable[[dict], Awaitable[None]],
    ) -> None:
        try:
            self._supervisor.check_review(
                review, context.get("implementation", {}).get("source", "")
            )
            validate_review_justifications(review, context)
            await check(review)
        except BotError as exc:
            await self._journal.record(
                "SupervisorDecision",
                {
                    "mode": "python",
                    "action": "reviewer",
                    "reason": str(exc),
                    "phase": phase,
                },
            )
            raise

    async def _request_advice(self, evidence: dict, allowed: set[str], phase: str) -> dict:
        await self._journal.record(
            "SupervisorContext",
            {
                "phase": phase,
                "evidence": evidence,
                "allowed_actions": sorted(allowed),
            },
        )

        async def check_advice(advice: dict) -> None:
            validate_advice(advice, evidence, allowed)

        advice = await self._roles.ask(
            "Supervisor",
            json.dumps(
                {
                    "evidence": evidence,
                    "allowed_actions": sorted(allowed),
                    "progress": self._journal.progress,
                    "evidence_examples": evidence_examples(evidence),
                    "instruction": "Resolve the conflict. Pointers are rooted in evidence, "
                    "not the wrapper: /implementation/source, NOT implementation.source "
                    "or /evidence/implementation/source. Quotes must be exact substrings. "
                    "Return unsupported objections to reviewer. "
                    "Route genuine defects to their owner. "
                    "You cannot approve activation or bypass tests and requirements.",
                }
            ),
            SUPERVISOR_SCHEMA,
            "supervisor",
            check=check_advice,
        )
        await self._journal.record("SupervisorDecision", {"mode": "llm", "phase": phase, **advice})
        return advice

    async def review(
        self,
        context: dict,
        schema: dict,
        phase: str,
        check: Callable[[dict], Awaitable[None]],
        supervision_context: dict | None = None,
    ) -> tuple[dict, str | None]:
        context = {**context, "user_request": self._request}
        assessment = {**context, **(supervision_context or {})}

        async def checked(review: dict) -> None:
            await self._verify_review(review, context, phase, check)

        review = await self._roles.ask(
            "Reviewer", json.dumps(context), schema, phase, check=checked
        )
        allowed = {"pm", "reviewer", "stop"}
        if phase == "reviewer":
            allowed.add("developer")

        last_advice = None
        # Each review can be arbitrated at most twice, within the shared call/time budgets.
        for repair_attempt in range(2):
            if not self._supervisor.needs_arbitration(review, assessment):
                return (
                    {**review, "supervisor_advice": last_advice} if last_advice else review
                ), None
            advice = await self._request_advice({**assessment, "review": review}, allowed, phase)
            last_advice = advice
            if advice["action"] == "stop":
                raise BotError("Supervisor зупинив конвеєр: " + advice["reason"])
            if advice["action"] != "reviewer":
                return {**review, "supervisor_advice": advice}, advice["action"]
            if repair_attempt == 1:
                raise BotError(
                    "Supervisor: Reviewer не узгодив зауваження з доказами; "
                    "вичерпано перегляди, кандидат і пояснення збережено."
                )
            review = await self._roles.ask(
                "Reviewer",
                json.dumps(_reviewer_repair_context(context, advice["evidence"])),
                schema,
                "reviewer_rework",
                check=checked,
                preferred_model=await self._roles.reviewer_repair_model(),
            )
        return review, None
