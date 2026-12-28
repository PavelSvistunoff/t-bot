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
