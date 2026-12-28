"""Regression tests for evidence-bearing reviewer objections surviving model retries."""

import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from t_bot.development_progress import ProgressReporter
from t_bot.development_supervisor import DevelopmentSupervisor
from t_bot.errors import BotError
from t_bot.team_evidence import (
    EvidenceError,
    anchored_review_objections,
    validate_review_justifications,
)
from t_bot.team_review import ReviewCoordinator
from t_bot.team_role_runs import RoleRunner, RunJournal
from t_bot.team_stages import CODE_REVIEW_SCHEMA

SOURCE = 'def check(node):\n    if node is None:\n        raise ValueError("Invalid")\n    pass\n'
CONTEXT = {
    "implementation": {"source": SOURCE, "manifest": {}},
    "spec": {"requirements": ["Reject invalid input"]},
    "quality_rules": "Report concrete consequences, not preferences.",
}
APPROVE = {"decision": "approve", "findings": []}


def rejection(pointer: str = "line 4", quote: str = "pass", valid_basis: bool = True) -> dict:
    return {
        "decision": "developer",
        "findings": ["Potential no-op validation"],
        "justifications": [
            {
                "finding_index": 0,
                "code": {"pointer": pointer, "quote": quote},
                "basis": {
                    "pointer": "/spec/requirements/0",
                    "quote": "Reject invalid input" if valid_basis else "invented requirement",
                },
                "impact": "Invalid input could be accepted",
            }
        ],
    }


def resolution(pointer: str = "/implementation/source") -> dict:
    return {
        **APPROVE,
        "resolutions": [
            {
                "objection_id": 0,
                "code": {"pointer": pointer, "quote": 'raise ValueError("Invalid")'},
                "reason": "Invalid None input is rejected before the no-op statement.",
            },
        ],
    }


def test_review_accepts_only_unique_exact_quote_at_indicated_source_line():
    review = rejection()
    validate_review_justifications(review, CONTEXT)
    assert anchored_review_objections(review, CONTEXT)[0]["code"] == {
        "pointer": "/implementation/source",
        "quote": "pass",
    }
    assert review["justifications"][0]["code"]["pointer"] == "line 4"


@pytest.mark.parametrize(
    "pointer,quote",
    [("line 99", "pass"), ("line 4", "raise ValueError"), ("line 4", "invented code")],
)
def test_review_never_treats_inaccurate_line_or_fabricated_quote_as_valid(pointer, quote):
    with pytest.raises(EvidenceError):
        validate_review_justifications(rejection(pointer, quote), CONTEXT)


def test_wrong_line_with_exact_unique_quote_is_an_allegation_not_confirmed_defect():
    review = rejection("line 99", valid_basis=False)
    assert anchored_review_objections(review, CONTEXT) == [
        {
            "code": {"pointer": "/implementation/source", "quote": "pass"},
            "basis": {"pointer": "/spec/requirements/0", "quote": "invented requirement"},
            "impact": "Invalid input could be accepted",
        }
    ]


def make_review_coordinator(settings, responses, attempts=3):
    settings.extension_team_stage_attempts = attempts
    settings.extension_team_fallback_models = ["fallback", "final"]
    report = {"id": "review-regression", "calls": 0, "events": []}
    journal = RunJournal(report, ProgressReporter(), AsyncMock())
    roles = SimpleNamespace(ask=AsyncMock(side_effect=copy.deepcopy(responses)))
    runner = RoleRunner(roles, settings, "primary", journal)
    coordinator = ReviewCoordinator("Validate input", DevelopmentSupervisor(3, 3), runner, journal)
    return coordinator, roles.ask, report


def review_team(settings, responses, attempts=3, supervision=None):
    coordinator, ask, report = make_review_coordinator(settings, responses, attempts)
    return (
        coordinator.review(
            CONTEXT,
            CODE_REVIEW_SCHEMA,
            "reviewer",
            AsyncMock(),
            supervision_context=supervision,
        ),
        ask,
        report,
    )


async def test_malformed_review_then_two_blank_approvals_cannot_activate(settings):
    task, ask, report = review_team(
        settings, [rejection("line 99", valid_basis=False), APPROVE, APPROVE]
    )
    with pytest.raises(BotError, match="approve не скасовує"):
        await task
    assert ask.await_count == 3
    assert '"objection_id": 0' in ask.await_args_list[1].args[2]
    assert '"quote": "pass"' in ask.await_args_list[2].args[2]
    assert report["calls"] == 3
    assert any(
        event["data"].get("unresolved_review_objections")
        for event in report["events"]
        if event["stage"] == "SupervisorDecision"
    )


async def test_later_reviewer_can_explicitly_resolve_grounded_allegations(settings):
    task, ask, _ = review_team(
        settings, [rejection("line 99", valid_basis=False), APPROVE, resolution()]
    )
    result, route = await task
    assert route is None
    assert result == resolution()
    assert ask.await_count == 3


async def test_out_of_scope_resolution_is_not_evidence(settings):
    task, _, _ = review_team(
        settings,
        [rejection("line 99"), resolution("/test_results"), resolution("/test_results")],
    )
    with pytest.raises(BotError, match="фактичного коду"):
        await task


async def test_unanchored_objection_is_not_automatically_a_blocking_defect(settings):
    task, ask, _ = review_team(settings, [rejection("line 4", "imaginary source"), APPROVE])
    result, route = await task
    assert result == APPROVE and route is None
    assert ask.await_count == 2


async def test_supervisor_repair_cannot_discard_valid_review_objection(settings):
    advice = {
        "action": "reviewer",
        "reason": "Passing QA conflicts with the objection; reconsider actual code.",
        "evidence": [{"pointer": "/test_results/passed", "quote": "true"}],
    }
    task, ask, _ = review_team(
        settings,
        [rejection(), advice, APPROVE, resolution()],
        supervision={"test_results": {"passed": True}, "qa_triage": APPROVE},
    )
    result, route = await task
    assert route is None and result["decision"] == "approve"
    assert result["resolutions"] == resolution()["resolutions"]
    assert ask.await_count == 4
    assert '"previous_review_objections"' in ask.await_args_list[2].args[2]
    assert '"objection_id": 0' in ask.await_args_list[3].args[2]


async def test_unchanged_candidate_in_new_round_still_has_unresolved_objection(settings):
    coordinator, ask, _ = make_review_coordinator(
        settings, [rejection(), APPROVE, APPROVE], attempts=1
    )
    check = AsyncMock()
    result, _ = await coordinator.review(CONTEXT, CODE_REVIEW_SCHEMA, "reviewer", check)
    assert result["decision"] == "developer"
    assert result["previous_review_objections"]
    formatting_only = copy.deepcopy(CONTEXT)
    formatting_only["implementation"]["source"] = "# Revised formatting\n" + SOURCE
    with pytest.raises(BotError, match="approve не скасовує"):
        await coordinator.review(formatting_only, CODE_REVIEW_SCHEMA, "reviewer", check)
    assert '"previous_review_objections"' in ask.await_args_list[1].args[2]
    changed = copy.deepcopy(CONTEXT)
    changed["implementation"]["source"] = SOURCE.replace("    pass\n", "    return True\n")
    result, _ = await coordinator.review(changed, CODE_REVIEW_SCHEMA, "reviewer", check)
    assert result == APPROVE
