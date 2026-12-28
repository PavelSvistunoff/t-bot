import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from t_bot.developer_recovery import DeveloperPatch, DeveloperPatchError, DeveloperRecovery
from t_bot.development_progress import ProgressReporter
from t_bot.development_supervisor import DevelopmentSupervisor
from t_bot.errors import BotError, ManifestValidationError
from t_bot.team_agents import RoleAgents, RoleOutputError, _parse_role_answer
from t_bot.team_role_runs import RoleRunner, RunJournal
from t_bot.team_rounds import DevelopmentRounds
from t_bot.team_stages import RoleStages, RoundState

SOURCE = (
    "def invoke(payload):\n"
    "    value = payload['value']\n"
    "    if isinstance(value, (int, float)):\n"
    "        return {'result': float(value)}\n"
    "    return {'error': 'Expected number'}\n"
)
MANIFEST = {"id": "numeric_tool", "permissions": [], "input_schema": {"type": "object"}}
PROPOSAL = {"source": SOURCE, "manifest": MANIFEST}
ERROR = "Independent probe value=True: expected descriptive error, got result=1.0"
FIX = "    if type(value) in (int, float):"


def edit(patch, start=3, end=3, replacement=None):
    return {
        "revision": patch.revision,
        "edits": [
            {
                "start_line": start,
                "end_line": end,
                "replacement": [FIX] if replacement is None else replacement,
            }
        ],
    }


def test_patch_preserves_every_unedited_line_and_manifest():
    patch = DeveloperPatch(PROPOSAL)
    response = edit(patch)
    assert '"3": "    if isinstance(value, (int, float)):"' in patch.instructions()
    parsed = _parse_role_answer("Developer", json.dumps(response), patch.schema())
    repaired = patch.apply(parsed)
    assert repaired["source"] == SOURCE.replace("    if isinstance(value, (int, float)):", FIX)
    assert repaired["manifest"] == MANIFEST
    assert PROPOSAL["source"] == SOURCE
    assert repaired["manifest"] is not MANIFEST


@pytest.mark.parametrize(
    "defect",
    ["revision", "overlap", "invalid_range", "bad_python", "unchanged", "newlines", "manifest"],
)
def test_patch_rejects_invalid_edits(defect):
    patch = DeveloperPatch(PROPOSAL)
    response = edit(patch)
    if defect == "revision":
        response["revision"] = "unknown"
    elif defect == "overlap":
        response["edits"].append(copy.deepcopy(response["edits"][0]))
    elif defect == "invalid_range":
        response["edits"][0]["end_line"] = 1
    elif defect == "bad_python":
        response["edits"][0]["replacement"] = ["    if"]
    elif defect == "unchanged":
        response["edits"][0]["replacement"] = [SOURCE.splitlines()[2]]
    elif defect == "newlines":
        response["edits"][0]["replacement"] = ["    pass\n    pass"]
    else:
        response["manifest"] = {"permissions": ["network"]}
    with pytest.raises(DeveloperPatchError):
        patch.apply(response)


def test_recovery_history_is_bounded_and_separate_from_valid_candidate():
    repair = DeveloperRecovery()
    for n in range(10):
        repair.remember(PROPOSAL, f"Defect {n}")
    context = repair.context({"source": "previous approved"}, {"validation_error": "Defect 9"})
    assert context["candidate"]["source"] == SOURCE
    assert not context["candidate_validated"]
    assert len(context["validation_history"]) == 6
    assert context["validation_history"][0]["error"] == "Defect 4"
    repair.clear_candidate()
    assert repair.context({}, {})["validation_history"]
    assert not repair.patch_allowed


async def test_rejected_source_survives_validation_and_is_repaired_before_qa(settings):
    state = RoundState({"objective": "Convert numeric input"}, "developer", {})
    previous = {"source": "def invoke(payload):\n    return {'result': 0}\n", "manifest": MANIFEST}
    state.last_valid_candidate = previous
    report = {"id": "repair", "events": [], "calls": 0}
    journal = RunJournal(report, ProgressReporter(), AsyncMock())
    supervisor = DevelopmentSupervisor(4, 6)
    rounds = DevelopmentRounds(settings)
    validation = AsyncMock(side_effect=BotError(ERROR))
    assert not await rounds.validate_developer_proposal(
        state,
        copy.deepcopy(PROPOSAL),
        validation,
        journal,
        supervisor=supervisor,
        round_number=1,
    )
    assert state.candidate == previous
    assert state.developer_recovery.rejected == PROPOSAL

    async def ask(role, context, schema, phase, **kwargs):
        assert role == "Developer" and "edits" in schema["properties"]
        assert "isinstance(value, (int, float))" in context and ERROR in context
        result = edit(DeveloperPatch(PROPOSAL))
        await kwargs["check"](result)
        return result

    repaired = await RoleStages("Convert numeric input", ask).propose_candidate(
        state, "Implement", {}, "", preferred_model="different-model"
    )
    assert repaired["source"] == SOURCE.replace(SOURCE.splitlines()[2], FIX)
    assert repaired["manifest"] == MANIFEST
    assert state.last_valid_candidate == previous
    # Execute the synthetic fixture in this test process; no Telegram/Ollama needed.
    namespace = {}
    exec(repaired["source"], namespace)
    assert namespace["invoke"]({"value": True}) == {"error": "Expected number"}
    assert namespace["invoke"]({"value": 5}) == {"result": 5.0}
    assert await rounds.validate_developer_proposal(
        state,
        repaired,
        AsyncMock(return_value=repaired),
        journal,
        supervisor=supervisor,
        round_number=2,
    )
    assert state.last_valid_candidate == repaired
    assert not state.developer_recovery.rejected
    assert state.developer_recovery.history[0]["error"] == ERROR


async def test_manifest_failure_keeps_source_but_allows_full_contract_repair(settings):
    state = RoundState({}, "developer", {})
    report = {"id": "manifest", "events": [], "calls": 0}
    journal = RunJournal(report, ProgressReporter(), AsyncMock())
    assert not await DevelopmentRounds(settings).validate_developer_proposal(
        state,
        copy.deepcopy(PROPOSAL),
        AsyncMock(side_effect=ManifestValidationError("bad manifest")),
        journal,
        supervisor=DevelopmentSupervisor(4, 6),
        round_number=1,
    )
    assert not state.developer_recovery.patch_allowed

    async def ask(role, context, schema, phase, **kwargs):
        assert SOURCE.splitlines()[2] in context
        assert "bad manifest" in context
        assert "edits" not in schema.get("properties", {})
        return PROPOSAL

    assert (
        await RoleStages("Convert", ask).propose_candidate(state, "", {}, "", preferred_model=None)
        == PROPOSAL
    )


async def test_failed_patch_falls_back_with_same_rejected_source():
    state = RoundState({}, "developer", {})
    state.developer_recovery.remember(PROPOSAL, ERROR)
    calls = []

    async def ask(role, context, schema, phase, **kwargs):
        calls.append(context)
        if "edits" in schema.get("properties", {}):
            raise DeveloperPatchError("invalid patch")
        assert "invalid patch" in context and ERROR in context
        assert SOURCE.splitlines()[2] in context
        return PROPOSAL

    assert (
        await RoleStages("Convert", ask).propose_candidate(state, "", {}, "", preferred_model=None)
        == PROPOSAL
    )
    assert len(calls) == 2


async def test_syntax_retry_sends_actual_rejected_source_and_error_to_alternate_model(settings):
    broken = {"source": "def invoke(payload):\n    return 'unterminated\n", "manifest": MANIFEST}
    schema = {"properties": {"source": {"type": "string"}, "manifest": {"type": "object"}}}
    settings.extension_team_stage_attempts = 2
    settings.extension_team_fallback_models = ["alternate"]
    generate = AsyncMock(side_effect=[json.dumps(broken), json.dumps(PROPOSAL)])
    runner = RoleRunner(
        RoleAgents(SimpleNamespace(generate=generate)),
        settings,
        "primary",
        RunJournal({"id": "syntax", "events": [], "calls": 0}, ProgressReporter(), AsyncMock()),
    )
    with pytest.raises(RoleOutputError):
        _parse_role_answer("Developer", json.dumps(broken), schema)
    assert await runner.ask("Developer", "Implement", schema, "developer") == PROPOSAL
    assert generate.await_args.args[0] == "alternate"
    context = generate.await_args.args[1]
    assert "REJECTED DEVELOPER SOURCE" in context
    assert "return 'unterminated" in context
    assert "diagnostic_lines" in context


async def test_expression_probe_diagnoses_input_when_worker_rejects_output():
    from t_bot.expression_checks import check_expression_conformance

    request = "Python math calculator: arithmetic operations: +, -. Return error for invalid input."
    manifest = {
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}},
        "output_schema": {
            "type": "object",
            "properties": {"result": {"type": "number"}, "error": {"type": "string"}},
        },
        "example": {"expression": "1+2"},
    }

    async def execute(directory, manifest, action, payload, **kwargs):
        expressions = {"2+3": 5, "7-4": 3, "-3-2": -5}
        exp = payload["expression"]
        if exp == "True":
            raise BotError("True is not of type 'number'")
        return {"result": expressions[exp]} if exp in expressions else {"error": "invalid"}

    with pytest.raises(BotError, match="bool is a subclass of int") as exc:
        await check_expression_conformance(
            SimpleNamespace(execute=execute), request, manifest, SOURCE, Path("/tmp")
        )
    assert "'True'" in str(exc.value)
    assert "descriptive error" in str(exc.value)


def test_targeted_repair_is_not_specific_to_math():
    original = {
        "source": (
            "def build_agent(model, api_base):\n"
            "    instruction = 'wrong'\n"
            "    return {'model': model, 'api_base': api_base, 'instruction': instruction}\n"
        ),
        "manifest": {"kind": "subagent", "entrypoint": "build_agent"},
    }
    patch = DeveloperPatch(original)
    response = edit(patch, start=2, end=2, replacement=["    instruction = 'summarize text'"])
    fixed = patch.apply(response)
    assert fixed["source"].splitlines()[0] == original["source"].splitlines()[0]
    assert fixed["source"].splitlines()[2] == original["source"].splitlines()[2]
    assert fixed["manifest"] == original["manifest"]


def test_recovery_retains_history_across_fresh_candidate_but_not_new_specification():
    state = RoundState({}, "developer", {"execution": {"tests_run": 2, "failures": ["error"]}})
    state.developer_recovery.remember(PROPOSAL, ERROR)
    state.start_fresh_candidate()
    assert state.developer_recovery.history[0]["error"] == ERROR
    assert not state.developer_recovery.rejected
    state.apply_specification_revision({"objective": "New approved specification"})
    assert not state.developer_recovery.history
