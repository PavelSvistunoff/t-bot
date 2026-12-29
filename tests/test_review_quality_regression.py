"""Regression tests for evidence-bearing reviewer objections surviving model retries."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from t_bot.development_progress import ProgressReporter
from t_bot.development_supervisor import DevelopmentSupervisor
from t_bot.errors import BotError
from t_bot.team_agents import RoleOutputError, _parse_role_answer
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
        [{**rejection(), "decision": "pm"}, advice, APPROVE, resolution()],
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


def test_reviewer_groups_each_defect_with_its_own_evidence():
    items = [
        {
            "finding": 'Missing validation, including "empty" input',
            **rejection()["justifications"][0],
        },
        {
            "finding": "Check failure path",
            **rejection("/implementation/source", "if node is None:")["justifications"][0],
        },
    ]
    for item in items:
        del item["finding_index"]
    answer = json.dumps({"decision": "developer", "findings": items})
    review = _parse_role_answer("Reviewer", answer, CODE_REVIEW_SCHEMA)
    assert review["findings"] == [item["finding"] for item in items]
    assert [item["finding_index"] for item in review["justifications"]] == [0, 1]
    validate_review_justifications(review, CONTEXT)
    items[1]["basis"]["quote"] = "invented"
    review = _parse_role_answer(
        "Reviewer", json.dumps({"decision": "pm", "findings": items}), CODE_REVIEW_SCHEMA
    )
    with pytest.raises(EvidenceError):
        validate_review_justifications(review, CONTEXT)
    assert len(anchored_review_objections(review, CONTEXT)) == 2


@pytest.mark.parametrize(
    "findings",
    [
        ["finding_index=0", "code={}", "basis={}", "impact=missing"],
        [{"finding": "Broken", "impact": "Data loss"}],
        [],
    ],
)
def test_reviewer_rejects_fragmented_or_incomplete_objections(findings):
    with pytest.raises(RoleOutputError):
        _parse_role_answer(
            "Reviewer",
            json.dumps({"decision": "developer", "findings": findings}),
            CODE_REVIEW_SCHEMA,
        )


def test_approval_keeps_image_claims_and_objection_resolutions():
    from t_bot.image_quality import image_review_schema
    from t_bot.team_evidence import REVIEW_RESOLUTIONS_SCHEMA

    schema = image_review_schema(CODE_REVIEW_SCHEMA)
    schema["properties"]["resolutions"] = REVIEW_RESOLUTIONS_SCHEMA
    resolution = {
        "objection_id": 0,
        "code": {"pointer": "/implementation/source", "quote": "if node is None:"},
        "reason": "The guard already rejects missing input.",
    }
    answer = {**APPROVE, "size_claims": [], "resolutions": [resolution]}
    assert _parse_role_answer("Reviewer", json.dumps(answer), schema) == answer


async def test_review_selects_scoped_references_and_resolves_with_exact_source(settings):
    context = {
        **CONTEXT,
        "implementation": {
            "source": 'def process(data):\n    return codec.read(data, mode="remove")\n',
            "manifest": {"config/key~": "safe"},
        },
    }
    coordinator, ask, report = make_review_coordinator(settings, [])

    async def answer(role, model, prompt, schema):
        data = json.JSONDecoder().raw_decode(prompt)[0]
        assert data["direct_call_targets_by_line"] == {"2": ["codec.read"]}
        assert "/implementation/manifest/config~1key~0" in data["manifest_refs"].values()
        assert "private QA data" not in prompt
        basis = next(
            k for k, v in data["basis_refs"].items() if v["path"] == "/spec/requirements/0"
        )
        finding = {
            "finding": "Check decoding",
            "impact": "input may be invalid",
            "code": "L2",
            "basis": basis,
        }
        for key, value in [("code", basis), ("basis", "L2"), ("code", "L999")]:
            with pytest.raises(RoleOutputError):
                _parse_role_answer(
                    role,
                    json.dumps({"decision": "developer", "findings": [{**finding, key: value}]}),
                    schema,
                )
        return _parse_role_answer(
            role, json.dumps({"decision": "developer", "findings": [finding]}), schema
        )

    ask.side_effect = answer
    review, _ = await coordinator.review(
        context,
        CODE_REVIEW_SCHEMA,
        "reviewer",
        AsyncMock(),
        {"test_results": {"private": "private QA data"}},
    )
    item = review["justifications"][0]
    assert item["code"] == {
        "pointer": "/implementation/source",
        "quote": '    return codec.read(data, mode="remove")',
    }
    assert item["basis"] == {"pointer": "/spec/requirements/0", "quote": "Reject invalid input"}

    async def resolve(role, model, prompt, schema):
        assert "previous_review_objections" in prompt
        return _parse_role_answer(
            role,
            json.dumps(
                {
                    **APPROVE,
                    "resolutions": [
                        {
                            "objection_id": 0,
                            "code": "L2",
                            "reason": "Mode is data passed to the decoder.",
                        }
                    ],
                }
            ),
            schema,
        )

    ask.side_effect = resolve
    approved, _ = await coordinator.review(context, CODE_REVIEW_SCHEMA, "reviewer", AsyncMock())
    assert approved["resolutions"][0]["code"] == item["code"]


async def test_host_issued_review_evidence_routes_directly_to_repair(settings):
    review = rejection()
    # The actual model selects these IDs, not quotes or fabricated pointers.
    review["justifications"][0]["code"] = "L4"
    review["justifications"][0]["basis"] = "B3"
    task, ask, _ = review_team(
        settings,
        [review],
        supervision={"test_results": {"passed": True}, "qa_triage": APPROVE},
    )
    result, route = await task
    assert route == "developer" and result["decision"] == "developer"
    assert result["justifications"][0]["code"]["quote"].strip() == "pass"
    assert ask.await_count == 1
