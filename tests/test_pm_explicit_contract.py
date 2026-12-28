import copy
import json

import jsonschema
import pytest

from t_bot.errors import BotError
from t_bot.qa_expectations import audit_specification
from t_bot.team_agents import _parse_role_answer
from t_bot.team_stages import RoleStages
from t_bot.tool_contract import (
    compile_compact_contract,
    validate_math_contract_example,
    validate_tool_contract,
)

TEXT = {
    "input_fields": [{"name": "content", "type": "string", "required": True}],
    "output_fields": [
        {"name": "normalized", "type": "string", "required": False},
        {"name": "error", "type": "string", "required": False},
    ],
    "output_cases": [["normalized"], ["error"]],
    "allow_extra_input": False,
    "allow_extra_output": False,
    "example": {"content": " HELLO "},
    "example_result": {"normalized": "hello"},
    "success_behavior": "Return normalized text.",
    "error_behavior": "Return a descriptive error.",
}
IMAGE = {
    **TEXT,
    "input_fields": [
        {"name": "width", "type": "integer", "required": True, "schema": {"minimum": 1}},
        {"name": "height", "type": "integer", "required": True, "schema": {"minimum": 1}},
    ],
    "output_fields": [
        {"name": "file_path", "type": "string", "required": True},
        {
            "name": "metadata",
            "type": "object",
            "required": True,
            "schema": {"properties": {"pixels": {"type": "integer"}}, "required": ["pixels"]},
        },
    ],
    "output_cases": [],
    "example": {"width": 100, "height": 100},
    "example_result": {"file_path": "test.png", "metadata": {"pixels": 10000}},
}
MATH = {
    **TEXT,
    "input_fields": [{"name": "expression", "type": "string", "required": True}],
    "output_fields": [
        {"name": "result", "type": "number", "required": False},
        {"name": "error", "type": "string", "required": False},
    ],
    "output_cases": [["result"], ["error"]],
    "example": {"expression": "(sin(0) + cos(0)) * 2"},
    "example_result": {"result": 2},
}
SPEC = {
    "objective": "Create the requested tool",
    "requirements": ["Preserve the requested functionality"],
    "acceptance_criteria": ["Correct output"],
    "happy_path": ["Return result"],
    "failure_path": ["Return descriptive error"],
}


@pytest.mark.parametrize("proposal", [TEXT, IMAGE, MATH])
def test_generic_compiler_supports_different_tool_interfaces(proposal):
    contract = compile_compact_contract(proposal)
    validate_tool_contract(contract)
    assert contract["example"] == proposal["example"]
    assert contract["example_result"] == proposal["example_result"]
    if proposal["output_cases"]:
        validator = jsonschema.Draft202012Validator(contract["output_schema"])
        assert validator.is_valid({"error": "Invalid input"})
        assert not validator.is_valid({**contract["example_result"], "error": "wrong"})
    if proposal == IMAGE:
        assert contract["output_schema"]["properties"]["metadata"]["required"] == ["pixels"]


@pytest.mark.parametrize(
    "defect", ["duplicate", "unknown_case", "overlap", "type", "ref", "example"]
)
def test_compact_does_not_accept_ambiguous_or_invalid_interface(defect):
    proposal = copy.deepcopy(TEXT)
    if defect == "duplicate":
        proposal["input_fields"].append(proposal["input_fields"][0])
    elif defect == "unknown_case":
        proposal["output_cases"] = [["invented"]]
    elif defect == "overlap":
        proposal["output_cases"] = [["normalized"], ["normalized", "error"]]
    elif defect == "type":
        proposal["input_fields"][0]["schema"] = {"type": "integer"}
    elif defect == "ref":
        proposal["input_fields"][0]["schema"] = {"$ref": "https://example.invalid/a"}
    else:
        proposal["example"]["content"] = 42
    with pytest.raises(BotError):
        compile_compact_contract(proposal)


def test_math_verifier_is_additional_not_a_generic_interface_requirement():
    contract = compile_compact_contract(MATH)
    wrong = {**contract, "example_result": {"result": 1}}
    with pytest.raises(BotError, match="2.0"):
        validate_math_contract_example("Create a scientific calculator", wrong)
    validate_math_contract_example("Create a scientific calculator", contract)
    validate_math_contract_example("Return text", compile_compact_contract(TEXT))


def test_inline_json_result_contradiction_is_audited():
    spec = {**SPEC, "acceptance_criteria": ['`(sin(0) + cos(0)) * 2` returns `{"result": 1}`.']}
    result = audit_specification("Create a scientific calculator", spec)
    assert not result["passed"]
    assert result["corrections"][0]["suggested"].endswith('{"result": 2.0}`.')


@pytest.mark.parametrize("proposal", [TEXT, IMAGE, MATH])
@pytest.mark.parametrize("compact", [False, True])
async def test_failed_combined_pm_recovers_for_arbitrary_tool(proposal, compact):
    calls = []

    async def ask(role, context, schema, phase, **kwargs):
        calls.append((phase, tuple(schema["properties"])))
        if len(calls) == 1:
            assert kwargs["max_attempts"] == 2
            raise BotError("PM: contract validation failed")
        if len(calls) == 2:
            assert "tool_contract" not in schema["properties"]
            assert schema["properties"]["objective"] == {"const": SPEC["objective"]}
            result = SPEC.copy()
        elif len(calls) == 3:
            assert kwargs["max_attempts"] == 2
            assert set(schema["properties"]) == {"tool_contract"}
            if compact:
                raise BotError("PM: malformed full schema")
            result = {"tool_contract": compile_compact_contract(proposal)}
        else:
            assert "input_fields" in schema["properties"]
            result = proposal
        result = _parse_role_answer(role, json.dumps(result), schema)
        await kwargs["check"](result)
        return result

    task = "Create a scientific calculator" if proposal == MATH else "Create a tool"
    final = await RoleStages(task, ask)._finalize_specification(SPEC, SPEC)
    assert final["tool_contract"] == compile_compact_contract(proposal)
    assert final["objective"] == SPEC["objective"]
    assert len(calls) == (4 if compact else 3)


def test_generic_compiler_rejects_changes_to_fixed_schema():
    fixed = {"properties": {"manifest": {"properties": {"example": {"const": {"other": 1}}}}}}
    with pytest.raises(BotError, match="caller-owned"):
        compile_compact_contract(TEXT, fixed)
