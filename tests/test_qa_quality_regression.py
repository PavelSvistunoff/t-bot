import json
import math
from unittest.mock import AsyncMock

import pytest

from t_bot.errors import BotError
from t_bot.expression_checks import (
    check_expression_conformance,
    expression_coverage,
    expression_probes,
)
from t_bot.qa_expectations import reference_math
from t_bot.team_agents import RoleOutputError, _parse_role_answer
from t_bot.team_stages import RoleStages

REQUEST = """Create a scientific calculator tool named `scientific_calculator`.
- Basic arithmetic: `+`, `-`, *, `/`, `**` (exponentiation).
- Mathematical functions: `sqrt`, `sin`, `cos`, `tan`, `log`, `log10`.
- Constants: `pi`, `e`.
- Trigonometry is in radians.
- Safety: no eval or exec, no file or network access.
- Error handling: return a clear error for invalid or mathematically undefined expressions.
"""
MANIFEST = {
    "id": "scientific_calculator",
    "kind": "tool",
    "input_schema": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    "output_schema": {
        "type": "object",
        "properties": {"result": {"type": "number"}, "error": {"type": "string"}},
    },
    "example": {"expression": "(sin(0) + cos(0)) * 2"},
}


def test_probes_cover_features_omitted_by_live_qa():
    probes = expression_probes(REQUEST, MANIFEST)
    assert len(probes) == 20
    features = {probe.feature for probe in probes}
    assert {
        "+",
        "-",
        "*",
        "/",
        "**",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "log",
        "log10",
        "pi",
        "e",
    } <= features
    assert {"invalid syntax", "division by zero", "sqrt domain", "unknown function"} <= features
    assert any(probe.expression == "-3-2" and probe.expected == -5 for probe in probes)
    assert any(
        probe.expression == "log(2)" and math.isclose(probe.expected, math.log(2))
        for probe in probes
    )


@pytest.mark.parametrize(
    "user_request",
    [
        "A calculator with custom grammar supporting sin and cos.",
        "A calculator supporting radians? No, use degrees.",
        "Create a translator for Python functions: sin, cos.",
        "Create a calculator that must not support sin or cos.",
    ],
)
def test_probes_do_not_expand_unrelated_or_excluded_semantics(user_request):
    assert not expression_probes(user_request, MANIFEST)


def test_original_negative_constraints_override_appended_positive_spec():
    probes = expression_probes(
        "Calculator.\nFunctions: sin, cos, log.\nDo not support log.\nFunctions: log.",
        MANIFEST,
    )
    assert {probe.feature for probe in probes} == {"sin", "cos"}


def test_schema_restriction_is_respected():
    manifest = {
        **MANIFEST,
        "input_schema": {
            **MANIFEST["input_schema"],
            "properties": {"expression": {"type": "string", "maxLength": 3}},
        },
    }
    assert all(len(probe.expression) <= 3 for probe in expression_probes(REQUEST, manifest))


async def test_actual_calls_use_isolated_offline_candidate_and_record_evidence(tmp_path):
    async def execute(_directory, manifest, action, payload, **kwargs):
        assert manifest is MANIFEST and action == "invoke"
        assert kwargs == {
            "verified_source": b"candidate source",
            "validation_workspace": tmp_path,
            "offline": True,
        }
        result = reference_math(payload["expression"])
        return {"result": result} if result is not None else {"error": "Invalid expression"}

    sandbox = AsyncMock()
    sandbox.execute.side_effect = execute
    probes = await check_expression_conformance(
        sandbox, REQUEST, MANIFEST, "candidate source", tmp_path
    )
    assert len(probes) == sandbox.execute.await_count == 20
    assert {probe["feature"] for probe in probes} >= {"tan", "log10", "pi", "e", "**"}
    assert all(probe["passed"] for probe in probes)


@pytest.mark.parametrize("broken", ["-3-2", "2**3", "pi", "log10(100)", "True"])
async def test_wrong_implementation_blocks_validation_despite_green_generated_suite(
    tmp_path, broken
):
    async def execute(_directory, _manifest, _action, payload, **_kwargs):
        expression = payload["expression"]
        if expression == broken:
            return {"result": True} if expression == "True" else {"error": "Unsupported"}
        result = reference_math(expression)
        return {"result": result} if result is not None else {"error": "Invalid expression"}

    sandbox = AsyncMock()
    sandbox.execute.side_effect = execute
    with pytest.raises(BotError, match="Незалежна перевірка"):
        await check_expression_conformance(sandbox, REQUEST, MANIFEST, "candidate source", tmp_path)


def test_host_coverage_only_for_plain_fully_exercised_feature_lists():
    candidate = {
        "smoke_result": {
            "expression_checks": [
                {"feature": probe.feature, "expression": probe.expression, "passed": True}
                for probe in expression_probes(REQUEST, MANIFEST)
            ]
        }
    }
    criteria = {
        "R1": "Підтримка функцій: sqrt, sin, cos, tan, log, log10.",
        "R2": "Підтримка констант: pi, e.",
        "R3": "Functions: sin, exp.",
        "R4": "Functions: sin, cos and no network access.",
        "R5": "Functions: sin, cos with exact precision.",
    }
    coverage = expression_coverage(criteria, candidate)
    assert set(coverage) == {"R1", "R2"}
    assert coverage["R2"] == {
        "test": "host.expression_checks.R2",
        "reason": "Executed sandbox samples: pi, e",
    }


@pytest.mark.parametrize("lie", [True, False])
async def test_qa_cannot_attribute_independent_probes_to_wrong_generated_test(lie):
    candidate = {
        "smoke_result": {
            "expression_checks": [
                {"feature": "pi", "expression": "pi", "passed": True},
                {"feature": "e", "expression": "e", "passed": True},
            ]
        }
    }
    spec = {"requirements": ["Constants: pi, e."], "acceptance_criteria": ["The example works"]}

    async def ask(role, context, schema, phase, **kwargs):
        independent = json.loads(context)["independent_expression_checks"]
        assert independent["R1"]["test"] == "host.expression_checks.R1"
        answer = {
            "decision": "approve",
            "findings": [],
            "requirement_checks": {
                **({"R1": {"test": "suite.test_sin", "reason": "Checks pi and e"}} if lie else {}),
                "A1": {"test": "suite.test_sin", "reason": "Checks example"},
            },
        }
        return _parse_role_answer(role, json.dumps(answer), schema)

    result = RoleStages(REQUEST, ask).triage_qa_results(
        spec, candidate, "", {"passed": True, "test_ids": ["suite.test_sin"]}, {}
    )
    if lie:
        with pytest.raises(RoleOutputError):
            await result
    else:
        approved = await result
        assert approved["decision"] == "approve"
        assert approved["requirement_checks"]["R1"]["test"] == "host.expression_checks.R1"


@pytest.mark.parametrize("source", ["eval('1+1')", "builtins.exec('pass')"])
def test_explicit_no_eval_or_exec_is_checked_before_running_candidate(source):
    from t_bot.candidate_validation import verify_explicit_execution_restrictions

    with pytest.raises(BotError, match="заборонено"):
        verify_explicit_execution_restrictions("Absolutely no use of eval() or exec().", source)


def test_ast_parse_eval_mode_is_not_eval_call():
    from t_bot.candidate_validation import verify_explicit_execution_restrictions

    verify_explicit_execution_restrictions(
        "Категорично заборонено використання eval() або exec().",
        "ast.parse('1+1', mode='eval')",
    )
