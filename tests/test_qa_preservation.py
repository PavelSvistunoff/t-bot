import json

import pytest

from t_bot.errors import BotError
from t_bot.qa_suite import QaSuiteDraft
from t_bot.team_agents import _parse_role_answer
from t_bot.team_stages import RoleStages

HAPPY = "test_happy_units"
FAILURE = "test_failure_empty"
BODY = [
    "payload = {'text': 'cold'}",
    "result = extension.invoke(payload)",
    "self.assertEqual(result['value'], 2)",
    "payload = {'text': 'warm'}",
    "result = extension.invoke(payload)",
    "self.assertEqual(result['value'], 0.3)",
]
NEGATIVE = ["self.assertRaises(ValueError, extension.invoke, {})"]


def answer(schema, methods):
    data = {
        "tests": [{"name": name, "body": lines} for name, lines in methods.items()],
        "notes": "",
    }
    return _parse_role_answer("QA", json.dumps(data), schema)


async def suite():
    draft = QaSuiteDraft()
    await draft.check(answer(draft.schema, {HAPPY: BODY, FAILURE: NEGATIVE}))
    return draft.source


async def revise(previous, execution, methods):
    async def ask(role, context, schema, phase, **kwargs):
        result = answer(schema, methods)
        await kwargs["check"](result)
        return result

    return await RoleStages("Units", ask).write_qa_suite(
        {"requirements": [], "acceptance_criteria": []}, {}, {"execution": execution}, previous
    )


def failure(source):
    line = next(i for i, v in enumerate(source.splitlines(), 1) if "0.3" in v)
    return {"passed": False, "tests_run": 2, "failed_lines": {HAPPY: [line]}}


async def test_correct_only_failed_expectation_keeping_other_methods_and_inputs():
    previous = await suite()
    corrected = BODY[:-1] + ["self.assertAlmostEqual(result['value'], 0.3, places=10)"]
    result = await revise(previous, failure(previous), {HAPPY: corrected})
    assert result == previous.replace(BODY[-1], corrected[-1])


@pytest.mark.parametrize(
    "changed",
    [
        BODY[:3],
        BODY[3:],
        [s.replace("warm", "hot") for s in BODY],
        BODY[:-1] + ["self.assertTrue(True)"],
        [s.replace("cold", "cool") for s in BODY],
    ],
)
async def test_same_method_name_does_not_allow_scenario_loss(changed):
    previous = await suite()
    with pytest.raises(BotError, match=HAPPY):
        await revise(previous, failure(previous), {HAPPY: changed})


async def test_passing_suite_can_be_extended_without_overwriting_existing_methods():
    previous = await suite()
    passed = {"passed": True, "tests_run": 2}
    extended = await revise(
        previous, passed, {"test_happy_extra": ["self.assertEqual(extension.invoke('x'), 1)"]}
    )
    assert previous in extended
    with pytest.raises(BotError):
        await revise(previous, passed, {HAPPY: BODY[:3]})


async def test_runner_records_actual_site_and_reexecutes_the_complete_suite(tmp_path, monkeypatch):
    import sys

    from t_bot.sandbox_worker import run

    monkeypatch.setitem(sys.modules, "extension", None)
    (tmp_path / "extension.py").write_text(
        "def invoke(payload):\n"
        "    if not payload: raise ValueError\n"
        "    return {'value': 2 if payload['text']=='cold' else 0.1+0.2}\n"
    )
    request = {"directory": str(tmp_path), "manifest": {}, "action": "test"}
    previous = await suite()
    path = tmp_path / "tests.py"
    path.write_text(previous)
    execution = await run(request)
    assert execution["failed_lines"] == failure(previous)["failed_lines"]
    assert not execution["passed"]
    fixed = BODY[:-1] + ["self.assertAlmostEqual(result['value'], 0.3, places=10)"]
    path.write_text(await revise(previous, execution, {HAPPY: fixed}))
    again = await run(request)
    assert again["passed"] and again["tests_run"] == 2
    assert again["test_ids"] == execution["test_ids"]


@pytest.mark.parametrize(
    "assertion",
    [
        "self.assertIsNotNone(result['value'])",
        "self.assertTrue(result['value'])",
        "self.assertNotEqual(result['value'], 0.3)",
        "self.assertEqual(result['value'], 999)",
        "self.assertAlmostEqual(result['value'], 0.3, places=0)",
        "self.assertAlmostEqual(result['value'], 0.3, delta=100)",
        "self.assertAlmostEqual(result['value'], 999, places=10)",
        "assert result['value']",
    ],
)
async def test_repair_cannot_weaken_the_assertion_or_replace_oracle(assertion):
    previous = await suite()
    with pytest.raises(BotError, match=HAPPY):
        await revise(previous, failure(previous), {HAPPY: BODY[:-1] + [assertion]})


APPROVED = {
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
    "example": {"text": "hello"},
    "example_result": {"value": "HELLO"},
}
UPPER = [
    "result = extension.invoke({'text': 'hello'})",
    "self.assertEqual(result['value'], 'HELLO')",
]


async def _draft(body, *, previous="", execution=None):
    draft = QaSuiteDraft(previous=previous, execution=execution, approved_contract=APPROVED)
    methods = {HAPPY: body} if previous else {HAPPY: body, FAILURE: NEGATIVE}
    await draft.check(answer(draft.schema, methods))
    return draft.source


async def test_expected_value_can_be_corrected_only_from_exact_approved_example():
    bad = [UPPER[0], "self.assertEqual(result['value'], 'wrong')"]
    previous = await _draft(bad)
    site = next(i for i, line in enumerate(previous.splitlines(), 1) if "'wrong'" in line)
    execution = {"passed": False, "tests_run": 2, "failed_lines": {HAPPY: [site]}}
    with pytest.raises(BotError):
        await _draft(
            [UPPER[0], "self.assertEqual(result['value'], 'OTHER')"],
            previous=previous,
            execution=execution,
        )
    fixed = await _draft(UPPER, previous=previous, execution=execution)
    assert "self.assertEqual(result['value'], 'HELLO')" in fixed
    assert NEGATIVE[0] in fixed
    other = [UPPER[0].replace("hello", "world"), bad[1]]
    previous_other = await _draft(other)
    with pytest.raises(BotError):
        await _draft([other[0], UPPER[1]], previous=previous_other, execution=execution)


async def test_runner_repairs_wrong_call_only_at_proven_qa_error_and_reruns_all(
    tmp_path, monkeypatch
):
    import sys

    from t_bot.sandbox_worker import run

    monkeypatch.setitem(sys.modules, "extension", None)
    (tmp_path / "extension.py").write_text(
        "def invoke(payload):\n"
        "    if not payload: raise ValueError\n"
        "    return {'value': payload['text'].upper()}\n"
    )
    request = {"directory": str(tmp_path), "manifest": {}, "action": "test"}
    path = tmp_path / "tests.py"
    bad = ["result = extension.invoke()", UPPER[1]]
    previous = await _draft(bad)
    path.write_text(previous)
    execution = await run(request)
    assert execution["target"] == "qa"
    assert execution["qa_call_errors"] == execution["failed_lines"]
    with pytest.raises(BotError, match=HAPPY):
        await _draft(UPPER, previous=previous, execution={**execution, "qa_call_errors": {}})
    for invalid_input in ("{'text': 'other'}", "{'text': 42}", "{}"):
        with pytest.raises(BotError, match=HAPPY):
            await _draft(
                [f"result = extension.invoke({invalid_input})", UPPER[1]],
                previous=previous,
                execution=execution,
            )
    fixed = await _draft(UPPER, previous=previous, execution=execution)
    path.write_text(fixed)
    result = await run(request)
    assert result["passed"] and result["tests_run"] == 2
    assert result["test_ids"] == execution["test_ids"]


async def test_keyword_call_repair_preserves_the_original_values():
    previous = await _draft(["result = extension.invoke(text='hello')", UPPER[1]])
    line = next(i for i, value in enumerate(previous.splitlines(), 1) if "result = " in value)
    execution = {
        "passed": False,
        "tests_run": 2,
        "failed_lines": {HAPPY: [line]},
        "qa_call_errors": {HAPPY: [line]},
    }
    assert UPPER[0] in await _draft(UPPER, previous=previous, execution=execution)
    with pytest.raises(BotError):
        await _draft(
            [UPPER[0].replace("hello", "other"), UPPER[1]], previous=previous, execution=execution
        )


async def test_repair_protects_subagent_factory_calls():
    original = QaSuiteDraft(kind="subagent")
    bad = ["result = extension.build_agent('test-model')", "self.assertIsNotNone(result)"]
    negative = ["self.assertRaises(TypeError, extension.build_agent)"]
    await original.check(answer(original.schema, {HAPPY: bad, FAILURE: negative}))
    line = next(
        i for i, value in enumerate(original.source.splitlines(), 1) if "result = " in value
    )
    execution = {
        "passed": False,
        "tests_run": 2,
        "failed_lines": {HAPPY: [line]},
        "qa_call_errors": {HAPPY: [line]},
    }
    repaired = QaSuiteDraft(kind="subagent", previous=original.source, execution=execution)
    good = ["result = extension.build_agent('test-model', 'http://localhost:11434')", bad[1]]
    await repaired.check(answer(repaired.schema, {HAPPY: good}))
    assert negative[0] in repaired.source
    assert good[0] in repaired.source


async def test_exhausted_unsafe_repair_routes_to_pm_without_executing_new_suite(settings):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from t_bot.development_progress import ProgressReporter
    from t_bot.team_agents import RoleAgents
    from t_bot.team_role_runs import RoleRunner, RunJournal
    from t_bot.team_stages import RoundState

    previous = await suite()
    data = {
        "tests": [
            {
                "name": HAPPY,
                "body": BODY[:-1] + ["self.assertIsNotNone(result['value'])"],
            }
        ],
        "notes": "",
    }
    generate = AsyncMock(return_value=json.dumps(data))
    settings.extension_team_stage_attempts = 2
    settings.extension_team_fallback_models = ["fallback"]
    report = {"id": "qa-conflict", "calls": 0, "events": []}
    runner = RoleRunner(
        RoleAgents(SimpleNamespace(generate=generate)),
        settings,
        "primary",
        RunJournal(report, ProgressReporter(), AsyncMock()),
    )
    state = RoundState(
        {"requirements": [], "acceptance_criteria": []},
        target="qa",
        feedback={"execution": failure(previous)},
        tests=previous,
    )
    execute = AsyncMock()
    assessment = await RoleStages("Units", runner.ask).assess_qa(
        state,
        execute,
        reuse_tests=False,
    )
    assert assessment.target == "pm" and not assessment.approved
    assert assessment.execution["qa_repair_conflict"]
    assert state.tests == previous
    assert report["calls"] == 2
    execute.assert_not_awaited()
