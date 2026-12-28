import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from t_bot.errors import BotError
from t_bot.extension_generation import GenerationContract
from t_bot.manifest import Manifest
from t_bot.qa_expectations import audit_specification
from t_bot.team_agents import _parse_role_answer
from t_bot.team_role_runs import RoleRunner
from t_bot.team_rounds import DevelopmentRounds
from t_bot.team_stages import RoleStages, RoundState
from t_bot.tool_contract import explicit_tool_schemas, validate_tool_contract

INPUT = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
OUTPUT = {
    "type": "object",
    "properties": {"normalized": {"type": "string"}, "error": {"type": "string"}},
    "required": [],
}
REQUEST = (
    f"Normalize text.\n**Input Schema:**\n{json.dumps(INPUT)}\n"
    f"**Output Schema:**\n{json.dumps(OUTPUT)}"
)
SPEC = {
    "objective": "Normalize text",
    "requirements": ["Normalize text"],
    "acceptance_criteria": ["Return a normalized string"],
    "happy_path": ["Return normalized output"],
    "failure_path": ["Return a descriptive error"],
}
CONTRACT = {
    "input_schema": INPUT,
    "output_schema": OUTPUT,
    "example": {"text": "HELLO"},
    "example_result": {"normalized": "hello"},
    "success_behavior": "Return normalized text.",
    "error_behavior": "Return a descriptive error.",
}


def test_explicit_formal_schemas_are_read_verbatim_for_any_tool():
    assert explicit_tool_schemas(REQUEST) == {"input_schema": INPUT, "output_schema": OUTPUT}
    assert explicit_tool_schemas('Input Schema:\n{"text": "string"}') == {}
    assert explicit_tool_schemas("Input Schema:\n```json\n" + json.dumps(INPUT) + "\n```") == {
        "input_schema": INPUT
    }


@pytest.mark.parametrize(
    "bad",
    [
        'Input Schema:\n{"type": "array"}',
        'Input Schema:\n{"type": "object", "$ref": "https://example.invalid"}',
        'Input Schema:\n{"type": "object",',
    ],
)
def test_invalid_explicit_formal_schema_rejected_before_generation(bad):
    with pytest.raises(BotError):
        explicit_tool_schemas(bad)


def test_conflicting_formal_schemas_do_not_silently_overwrite():
    with pytest.raises(BotError, match="Суперечливі"):
        explicit_tool_schemas(REQUEST, 'Input Schema: {"type":"object"}')


async def test_generation_and_pm_keep_declared_fields_without_recopying():
    base = Manifest(
        id="normalizer", kind="tool", version=1, description="Normalize", example_usage="Normalize"
    )
    contract = GenerationContract.prepare(
        base, None, fixed_permissions=False, fixed_dependencies=False
    ).with_explicit_schemas(explicit_tool_schemas(REQUEST))
    assert contract.composition("normalizer") is None
    assert contract.base.input_schema == INPUT
    stages = RoleStages(REQUEST, AsyncMock())
    stages.set_developer_schema(contract.schema())
    schema = stages._final_spec_schema()
    public_fields = schema["properties"]["tool_contract"]
    assert "input_schema" not in public_fields["required"]
    assert public_fields["properties"]["input_schema"] == {"const": INPUT}
    answer = {
        **SPEC,
        "tool_contract": {
            k: v for k, v in CONTRACT.items() if k not in ("input_schema", "output_schema")
        },
    }
    parsed = _parse_role_answer("PM", json.dumps(answer), schema)
    await stages._check_interface(parsed)
    assert parsed["tool_contract"] == CONTRACT
    conflicting = copy.deepcopy(parsed)
    conflicting["tool_contract"]["input_schema"] = {"type": "object"}
    with pytest.raises(BotError):
        await stages._check_interface(conflicting)


def test_bare_untyped_object_cannot_silently_discard_named_properties():
    contract = {**CONTRACT, "input_schema": {"type": "object"}}
    with pytest.raises(BotError, match="declared properties"):
        validate_tool_contract(contract)
    contract["input_schema"]["additionalProperties"] = True
    validate_tool_contract(contract)


def test_report_labeled_numeric_example_is_not_silently_approved():
    case = "Вхід: (sin(0) + cos(0)), Вихід: [result: 2.0] (без множення)"
    spec = {**SPEC, "failure_path": [case]}
    audit = audit_specification("Create a calculator", spec)
    assert not audit["passed"]
    assert "[result: 1.0]" in audit["corrections"][0]["suggested"]


def test_qa_repair_uses_configured_alternatives_then_primary(settings):
    settings.extension_team_fallback_models = ["default", "coder", "reviewer"]
    runner = RoleRunner(None, settings, "default", None)
    assert [runner.qa_repair_model(i) for i in (1, 2, 3, 4)] == [
        "coder",
        "reviewer",
        "default",
        "coder",
    ]


async def test_round_schedule_uses_alternative_for_repeated_qa_rework(settings):
    settings.extension_team_max_rounds = 4
    settings.extension_team_recovery_enabled = False
    settings.extension_team_fallback_models = ["coder", "reviewer"]
    runner = RoleRunner(None, settings, "default", None)
    state = SimpleNamespace(target="developer")
    rounds = DevelopmentRounds(settings)
    observed = []
    async for plan in rounds.round_schedule(state, runner, None):
        observed.append(plan.qa_model)
        state.target = "qa"
    assert observed == [None, "coder", "reviewer", "default"]


async def test_qa_alternate_model_still_writes_and_triages_actual_tests():
    calls = []

    async def ask(role, context, schema, phase, **kwargs):
        calls.append((phase, kwargs["preferred_model"]))
        if phase == "qa_write":
            return {"tests": "real tests"}
        return {"decision": "qa", "findings": ["Fix inaccurate assertion"]}

    state = RoundState.from_specification_audit(
        SPEC, {"passed": True, "target": "pm", "findings": [], "corrections": []}
    )
    state.target = "qa"
    execution = {"passed": False, "tests_run": 7, "failures": ["assertion"]}
    execute = AsyncMock(return_value=(execution, {}))
    assessment = await RoleStages(REQUEST, ask).assess_qa(
        state,
        execute,
        reuse_tests=False,
        preferred_model="different-model",
        failed_triage_model="independent-critic",
    )
    execute.assert_awaited_once_with(state)
    assert calls == [("qa_write", "different-model"), ("qa_triage", "independent-critic")]
    assert not assessment.approved
