"""Regression cases based on the failed calculator report, without private report data."""

import copy
import json
import sys
from unittest.mock import AsyncMock

import pytest

from t_bot.errors import BotError
from t_bot.extension_team import TeamFailure
from t_bot.manifest import Manifest
from t_bot.sandbox_worker import run
from t_bot.spec_approval import render_spec
from t_bot.team_agents import _parse_role_answer
from t_bot.team_stages import QA_SCHEMA, QaAssessment, RoleStages
from t_bot.tool_contract import (
    bind_tool_schema,
    check_candidate_contract,
    validate_tool_contract,
)

CONTRACT = {
    "input_schema": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    "output_schema": {
        "type": "object",
        "properties": {"result": {"type": "number"}},
        "required": ["result"],
        "additionalProperties": False,
    },
    "example": {"expression": "2 + 2"},
    "example_result": {"result": 4},
    "success_behavior": "2 + 2 returns 4, sin(pi / 2) returns 1",
    "error_behavior": "Raise ValueError for invalid expressions",
}
SPEC = {
    "objective": "Calculate expressions",
    "requirements": ["Support math functions"],
    "acceptance_criteria": ["Return a number"],
    "happy_path": ["2 + 2 returns 4"],
    "failure_path": ["Invalid expressions raise ValueError"],
    "tool_contract": CONTRACT,
}
BAD = '''def invoke(payload: dict) -> dict:
    """Calculate a toy expression."""
    if payload["expression"] == "math.sin(math.pi / 2)":
        raise AttributeError("Attribute object has no attribute id")
    if payload["expression"] == "bad":
        raise ValueError("Invalid expression")
    return {"result": 4.0}
'''
GOOD = BAD.replace(
    'raise AttributeError("Attribute object has no attribute id")', 'return {"result": 1.0}'
)
TESTS = """import unittest
from extension import invoke
class CalculatorTests(unittest.TestCase):
    def test_happy_math(self):
        self.assertAlmostEqual(invoke({"expression": "math.sin(math.pi / 2)"})["result"], 1)
    def test_failure_syntax(self):
        with self.assertRaises(ValueError):
            invoke({"expression": "bad"})
"""


def manifest():
    return Manifest(
        id="precise_calculator",
        kind="tool",
        description="Calculate expressions",
        example_usage="Calculate 2 + 2",
        **{
            key: copy.deepcopy(CONTRACT[key])
            for key in ("input_schema", "output_schema", "example")
        },
    ).model_dump()


def proposal(source=GOOD):
    return {"source": source, "manifest": manifest()}


def test_pm_contract_is_bound_and_visible():
    stages = RoleStages("Calculate", AsyncMock())
    schema = stages._final_spec_schema()
    assert "tool_contract" in schema["required"]
    with pytest.raises(BotError):
        _parse_role_answer(
            "PM", json.dumps({k: v for k, v in SPEC.items() if k != "tool_contract"}), schema
        )
    assert _parse_role_answer("PM", json.dumps(SPEC), schema) == SPEC
    original = {"properties": {"manifest": Manifest.model_json_schema()}}
    bound = bind_tool_schema(original, SPEC)
    assert all(
        bound["properties"]["manifest"]["properties"][key]["const"] == CONTRACT[key]
        for key in ("input_schema", "output_schema", "example")
    )
    assert "const" not in original["properties"]["manifest"]["properties"]["input_schema"]
    assert "6. Публічний контракт" in render_spec("code", 1, "calc", "Calculate", SPEC)


@pytest.mark.parametrize("field", ["input_schema", "output_schema", "example"])
def test_developer_cannot_change_approved_interface(field):
    changed = proposal()
    changed["manifest"][field] = {}
    with pytest.raises(BotError, match="погоджений контракт"):
        check_candidate_contract(SPEC, changed)
    check_candidate_contract(SPEC, proposal())


def test_pm_rejects_invalid_example_and_caller_conflicts():
    broken = copy.deepcopy(CONTRACT)
    broken["example"] = {"expression": 42}
    with pytest.raises(BotError, match="контракт ТЗ"):
        validate_tool_contract(broken)
    broken = copy.deepcopy(CONTRACT)
    broken["example_result"] = {"result": "4"}
    with pytest.raises(BotError, match="контракт ТЗ"):
        validate_tool_contract(broken)
    fixed = {"properties": {"manifest": {"properties": {"example": {"const": {}}}}}}
    with pytest.raises(BotError, match="caller-owned"):
        validate_tool_contract(CONTRACT, fixed)


@pytest.mark.parametrize(
    "source",
    [
        "from __main__ import SafeMathEvaluator",
        "from extension import SafeMathEvaluator",
        "assert invoke({'expression': '2 + 2'}) == 4",
        "import extension as e\nclass Tests:\n"
        "    def test_example(self):\n        e.SafeMathEvaluator()",
    ],
)
def test_qa_rejects_nonpublic_or_module_scope_tests(source):
    with pytest.raises(BotError, match="QA:"):
        _parse_role_answer("QA", json.dumps({"tests": source.splitlines(), "notes": ""}), QA_SCHEMA)


async def run_fixture(tmp_path, source, tests):
    (tmp_path / "extension.py").write_text(source)
    (tmp_path / "tests.py").write_text(tests)
    return await run({"action": "test", "directory": str(tmp_path), "manifest": manifest()})


async def test_worker_identifies_real_code_error_and_keeps_failure_gate(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "extension", None)
    result = await run_fixture(tmp_path, BAD, TESTS)
    assert not result["passed"] and result["target"] == "developer"
    assert result["tests_run"] == 2
    assert QaAssessment(result, {}, {"decision": "qa"}).target == "developer"
    assert (await run_fixture(tmp_path, GOOD, TESTS))["passed"]


async def test_worker_identifies_qa_import_failure(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "extension", None)
    result = await run_fixture(tmp_path, GOOD, "from __main__ import SafeMathEvaluator")
    assert result["target"] == "qa" and not result["passed"]
    assert result["tests_run"] == 0


async def test_worker_leaves_wrong_expected_value_ambiguous(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "extension", None)
    result = await run_fixture(tmp_path, GOOD, TESTS.replace('["result"], 1)', '["result"], 2)'))
    assert not result["passed"] and result["failures"]
    assert "target" not in result


async def test_qa_infrastructure_is_not_assigned_to_qa(components, monkeypatch, tmp_path):
    _, extensions, sandbox, _ = components
    monkeypatch.setattr(sandbox, "execute", AsyncMock(side_effect=BotError("Sandbox unavailable")))
    result = await extensions.validation.execute_tests(proposal(), TESTS, directory=tmp_path)
    assert result["target"] == "infrastructure" and not result["passed"]


@pytest.mark.team
async def test_real_report_route_replays_same_tests_on_developer_fix(
    components, settings, monkeypatch, tmp_path
):
    _, extensions, _, _ = components
    team = extensions.team
    settings.extension_team_max_rounds = 3
    monkeypatch.setattr(
        team.web,
        "search",
        lambda *_: {"results": [{"title": "Python math", "url": "https://docs.python.org/3/"}]},
    )
    monkeypatch.setitem(sys.modules, "extension", None)
    developers = []
    qa_writes = []

    async def ask(role, model, context, schema):
        if role == "Developer":
            developers.append(context)
            return proposal(BAD if len(developers) == 1 else GOOD)
        if role == "QA" and "tests" in schema["properties"]:
            qa_writes.append(context)
            return {"tests": TESTS, "notes": "Test public API."}
        if role == "QA":
            # Only the passing suite is sent to model triage, never the confirmed code crash.
            assert json.loads(context)["test_results"]["passed"]
            return {"decision": "approve", "findings": []}
        if role == "Reviewer":
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python math documentation"]}
        if "source_checks" in schema["properties"]:
            return {
                **SPEC,
                "source_checks": [
                    {
                        "url": "https://docs.python.org/3/",
                        "quote": "Official Python documentation",
                        "conclusion": "Use math.",
                    }
                ],
            }
        return copy.deepcopy(SPEC)

    monkeypatch.setattr(team.roles, "ask", ask)

    async def execute(candidate, tests):
        assert tests == TESTS
        return await run_fixture(tmp_path, candidate["source"], tests)

    result = await team.run(
        request=SPEC["objective"],
        extension_id="precise_calculator",
        kind="tool",
        user_id=1,
        model="fake",
        developer_context="Implement",
        developer_schema={"properties": {"manifest": Manifest.model_json_schema()}},
        validate=AsyncMock(side_effect=lambda candidate: candidate),
        execute_tests=execute,
    )
    assert len(developers) == 2 and len(qa_writes) == 1
    assert "AttributeError" in developers[-1]
    report = team.report(result["team_run_id"], 1)
    assert report["status"] == "approved"
    assert [e["data"]["target"] for e in report["events"] if e["stage"] == "Rework"] == [
        "developer"
    ]
    assert report["final_spec"]["tool_contract"] == CONTRACT


@pytest.mark.team
async def test_infrastructure_stops_without_model_rework(components, settings, monkeypatch):
    _, extensions, _, _ = components
    team = extensions.team
    monkeypatch.setattr(
        team.web,
        "search",
        lambda *_: {
            "results": [{"title": "Python", "url": "https://docs.python.org/3/"}],
        },
    )
    counts = []

    async def ask(role, model, context, schema):
        counts.append(role)
        if role == "Developer":
            return proposal()
        if role == "QA":
            return {"tests": TESTS, "notes": "Public API"}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        if "source_checks" in schema["properties"]:
            return {
                **SPEC,
                "source_checks": [
                    {
                        "url": "https://docs.python.org/3/",
                        "quote": "Official Python documentation",
                        "conclusion": "Use math.",
                    }
                ],
            }
        return copy.deepcopy(SPEC)

    monkeypatch.setattr(team.roles, "ask", ask)
    with pytest.raises(TeamFailure) as failed:
        await team.run(
            request=SPEC["objective"],
            extension_id="precise_calculator",
            user_id=1,
            model="fake",
            developer_context="Implement",
            developer_schema={"properties": {"manifest": Manifest.model_json_schema()}},
            validate=AsyncMock(side_effect=lambda candidate: candidate),
            execute_tests=AsyncMock(
                return_value={
                    "passed": False,
                    "target": "infrastructure",
                    "feedback": "Sandbox unavailable",
                }
            ),
        )
    assert counts.count("QA") == 1 and counts.count("Developer") == 1
    assert failed.value.report["last_valid_candidate"]["source"] == GOOD
    assert failed.value.report["tests"] == TESTS


def _wrapped_pm_spec(*, explicit_result=True):
    spec = copy.deepcopy(SPEC)
    contract = spec["tool_contract"]
    expected = {"result": 1.0, "error": None}
    contract["output_schema"]["properties"]["error"] = {"type": ["string", "null"]}
    contract["example"] = {
        "input": {"expression": "sin(0) + cos(0)"},
        "output": expected,
    }
    if explicit_result:
        contract["example_result"] = expected
    else:
        contract.pop("example_result")
    return spec


@pytest.mark.parametrize("explicit_result", [True, False])
def test_pm_repairs_reported_wrapped_example_without_changing_contract(explicit_result):
    spec = _wrapped_pm_spec(explicit_result=explicit_result)
    original = copy.deepcopy(spec)
    schema = RoleStages("Calculate", AsyncMock())._final_spec_schema()
    parsed = _parse_role_answer("PM", json.dumps(spec), schema)
    actual = parsed["tool_contract"]
    assert actual["example"] == {"expression": "sin(0) + cos(0)"}
    assert actual["example_result"] == {"result": 1.0, "error": None}
    assert actual["input_schema"] == original["tool_contract"]["input_schema"]
    assert actual["output_schema"] == original["tool_contract"]["output_schema"]
    validate_tool_contract(actual)
    assert spec == original


@pytest.mark.parametrize("field", ["input", "output", "conflict", "ref", "null_conflict"])
def test_pm_does_not_repair_invalid_or_conflicting_example(field):
    spec = _wrapped_pm_spec()
    contract = spec["tool_contract"]
    if field == "input":
        contract["example"]["input"] = {"expression": 42}
        match = r"example.input"
    elif field == "output":
        contract["example"]["output"] = {"result": "wrong"}
        match = r"example.output"
    elif field == "ref":
        contract["input_schema"]["$ref"] = "https://example.invalid/schema"
        match = "references"
    else:
        contract["example_result"] = None if field == "null_conflict" else {"result": 2}
        match = "conflicts"
    with pytest.raises(BotError, match=match):
        _parse_role_answer(
            "PM", json.dumps(spec), RoleStages("Calculate", AsyncMock())._final_spec_schema()
        )


def test_pm_does_not_unwrap_legitimate_input_output_payload():
    spec = _wrapped_pm_spec()
    contract = spec["tool_contract"]
    contract["input_schema"] = {
        "type": "object",
        "required": ["input", "output"],
        "properties": {"input": {"type": "object"}, "output": {"type": "object"}},
        "additionalProperties": False,
    }
    parsed = _parse_role_answer(
        "PM", json.dumps(spec), RoleStages("Calculate", AsyncMock())._final_spec_schema()
    )
    assert parsed == spec
    validate_tool_contract(parsed["tool_contract"])


def test_normalized_pm_example_still_requires_caller_owned_input():
    spec = _wrapped_pm_spec()
    parsed = _parse_role_answer(
        "PM", json.dumps(spec), RoleStages("Calculate", AsyncMock())._final_spec_schema()
    )
    fixed = {"properties": {"manifest": {"properties": {"example": {"const": {}}}}}}
    with pytest.raises(BotError, match="caller-owned"):
        validate_tool_contract(parsed["tool_contract"], fixed)


def test_wrapped_numeric_example_accepts_equivalent_json_number():
    spec = _wrapped_pm_spec()
    spec["tool_contract"]["example_result"] = {"result": 1, "error": None}
    parsed = _parse_role_answer(
        "PM", json.dumps(spec), RoleStages("Calculate", AsyncMock())._final_spec_schema()
    )
    assert parsed["tool_contract"]["example_result"] == {"result": 1, "error": None}
    validate_tool_contract(parsed["tool_contract"])


def test_wrapped_example_does_not_equate_numeric_and_boolean_values():
    spec = _wrapped_pm_spec()
    contract = spec["tool_contract"]
    contract["output_schema"]["properties"]["result"] = {"type": ["number", "boolean"]}
    contract["example_result"] = {"result": True, "error": None}
    with pytest.raises(BotError, match="conflicts"):
        _parse_role_answer(
            "PM", json.dumps(spec), RoleStages("Calculate", AsyncMock())._final_spec_schema()
        )


@pytest.mark.parametrize("field", ["input_schema", "output_schema"])
def test_pm_generation_requires_explicit_field_maps(field):
    schema = RoleStages("Calculate", AsyncMock())._final_spec_schema()
    proposal = copy.deepcopy(SPEC)
    proposal["tool_contract"][field] = {"type": "object"}
    with pytest.raises(BotError, match="properties"):
        _parse_role_answer("PM", json.dumps(proposal), schema)
    assert _parse_role_answer("PM", json.dumps(SPEC), schema) == SPEC
