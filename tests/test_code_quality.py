import json

import pytest

from t_bot.arithmetic_checks import addition_examples, check_addition_precision
from t_bot.code_quality import QUALITY_RULES, review_signals
from t_bot.errors import BotError
from t_bot.manifest import Manifest
from t_bot.sandbox import Sandbox
from t_bot.team_agents import RoleOutputError, _parse_role_answer
from t_bot.team_stages import RoleStages


def calculator():
    return Manifest(
        id="calculator",
        kind="tool",
        version=1,
        description="Calculator",
        example_usage="1 + 2",
        input_schema={
            "type": "object",
            "properties": {
                "operand_a": {"type": "number"},
                "operand_b": {"type": "number"},
                "operator": {"enum": ["+", "-", "*", "/"]},
            },
        },
        output_schema={"type": "object", "properties": {"result": {"type": "number"}}},
    ).model_dump()


@pytest.mark.sandbox
@pytest.mark.parametrize(
    ("expression", "failure"),
    [
        ("float(a + b)", "9007199254740993"),
        ("a + b", "0.30000000000000004"),
        ("a + b if isinstance(a, int) else float(Decimal(str(a)) + Decimal(str(b)))", None),
    ],
)
async def test_calculator_precision_in_isolated_workspace(settings, tmp_path, expression, failure):
    source = f'''from decimal import Decimal

def invoke(payload: dict) -> dict:
    """Add numbers."""
    a, b = payload["operand_a"], payload["operand_b"]
    return {{"result": {expression}}}
'''
    check = check_addition_precision(Sandbox(settings), calculator(), source, tmp_path / "probe")
    if failure:
        with pytest.raises(BotError, match=failure):
            await check
    else:
        assert await check == 2


def test_precision_examples_respect_input_domain():
    manifest = calculator()
    props = manifest["input_schema"]["properties"]
    props["operand_a"]["maximum"] = 10
    assert len(addition_examples(manifest)) == 1
    props["operand_b"]["type"] = "integer"
    assert not addition_examples(manifest)


def test_review_signals_identify_concrete_lines_without_rejecting_code():
    source = """class Calculator:
    def __init__(self): pass
    def calculate(self, value):
        try:
            return float(value)
        except Exception:
            return None
"""
    assert [item["line"] for item in review_signals(source)] == [2, 5, 6]
    assert "KISS" in QUALITY_RULES and "YAGNI" in QUALITY_RULES
    assert not review_signals("def add(a, b): return a + b")


@pytest.mark.parametrize("evidence", ["missing", "invented", "uncovered", "valid"])
async def test_qa_requires_executed_evidence_per_criterion(evidence):
    async def ask(role, context, schema, phase):
        assert set(json.loads(context)["checklist"]) == {"R1", "A1"}
        checks = {"R1": {"test": "test_happy_add", "reason": "Checks the sum"}}
        if evidence != "missing":
            checks["A1"] = {
                "test": "test_happy_add" if evidence == "valid" else evidence,
                "reason": "Checks result precision",
            }
        answer = {"decision": "approve", "findings": [], "requirement_checks": checks}
        return _parse_role_answer(role, json.dumps(answer), schema)

    spec = {"requirements": ["Add"], "acceptance_criteria": ["Exact result"]}
    result = RoleStages("Add", ask).triage_qa_results(
        spec, {}, "", {"passed": True, "test_ids": ["test_happy_add"]}, {}
    )
    if evidence in {"missing", "invented"}:
        with pytest.raises(RoleOutputError):
            await result
    else:
        assert (await result)["decision"] == ("qa" if evidence == "uncovered" else "approve")
