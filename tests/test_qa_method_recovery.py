import ast
import json

import pytest

from t_bot.errors import BotError
from t_bot.team_agents import RoleOutputError, _parse_role_answer
from t_bot.team_stages import QA_SCHEMA, RoleStages


def response(schema, *cases):
    tests = [{"name": name, "body": body} for name, body in cases]
    return _parse_role_answer("QA", json.dumps({"tests": tests, "notes": ""}), schema)


@pytest.mark.parametrize("kind,entrypoint", [("tool", "invoke"), ("subagent", "build_agent")])
async def test_write_keeps_valid_methods_across_degrading_attempts(kind, entrypoint):
    good = ("test_happy_text", ["self.assertTrue(callable(extension." + entrypoint + "))"])
    broken = ("test_failure_input", ["payload = 'bad'input'", "self.assertFalse(payload)"])
    second = ("test_failure_missing", ["pass"])

    async def ask(role, context, schema, phase, **options):
        check = options["check"]
        with pytest.raises(BotError, match="test_failure_input"):
            await check(response(schema, good, broken, second))
        feedback = json.loads(options["retry_context"]())
        assert feedback["failed_tests"][0]["line"] == 1
        assert "bad'input" in feedback["failed_tests"][0]["snippet"]
        fixed = (broken[0], ["self.assertRaises(TypeError, extension." + entrypoint + ")"])
        with pytest.raises(BotError, match="test_failure_missing"):
            await check(response(schema, fixed, second))
        with pytest.raises(RoleOutputError):
            response(schema, good)
        with pytest.raises(RoleOutputError):
            _parse_role_answer(role, json.dumps({"tests": ["R1"], "notes": ""}), schema)
        last = response(
            schema,
            (
                second[0],
                [
                    "with self.assertRaises(TypeError):",
                    "    extension." + entrypoint + "(None, None, None)",
                ],
            ),
        )
        await check(last)
        return last

    source = await RoleStages("Transform text", ask, kind=kind).write_qa_suite(
        {"requirements": ["Transform text"], "acceptance_criteria": []}, {}, {}, ""
    )
    tree = ast.parse(source)
    assert [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)] == [
        good[0],
        broken[0],
        second[0],
    ]
    assert "callable(extension." in source
    assert f"from extension import {entrypoint}" in source


@pytest.mark.parametrize("values", [["R1", "R2"], ["smoke_result"]])
def test_ids_are_not_python_tests(values):
    with pytest.raises(RoleOutputError, match="body"):
        _parse_role_answer("QA", json.dumps({"tests": values, "notes": ""}), QA_SCHEMA)


async def test_runner_repairs_one_method_and_worker_executes_both(settings, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from t_bot.development_progress import ProgressReporter
    from t_bot.sandbox_worker import run
    from t_bot.team_agents import RoleAgents
    from t_bot.team_role_runs import RoleRunner, RunJournal

    happy = {
        "name": "test_happy_text",
        "body": ["self.assertEqual(extension.invoke('hello'), 'HELLO')"],
    }
    broken = {"name": "test_failure_text", "body": ["extension.invoke('bad'input')"]}
    repaired = {
        **broken,
        "body": ["with self.assertRaises(ValueError):", "    extension.invoke('')"],
    }
    replies = [[happy, broken], ["R1", "A2"], [repaired]]
    generate = AsyncMock(
        side_effect=[json.dumps({"tests": items, "notes": ""}) for items in replies]
    )
    settings.extension_team_stage_attempts = 3
    settings.extension_team_fallback_models = ["fallback", "final"]
    report = {"id": "qa-repair", "calls": 0, "events": []}
    journal = RunJournal(report, ProgressReporter(), AsyncMock())
    runner = RoleRunner(
        RoleAgents(SimpleNamespace(generate=generate)), settings, "primary", journal
    )
    source = await RoleStages("Uppercase", runner.ask).write_qa_suite(
        {"requirements": ["Uppercase"], "acceptance_criteria": []}, {}, {}, ""
    )
    assert report["calls"] == 3
    assert "test_failure_text" in generate.await_args.args[1]
    assert "test_happy_text" in source
    monkeypatch.setitem(sys.modules, "extension", None)
    (tmp_path / "tests.py").write_text(source)
    (tmp_path / "extension.py").write_text(
        "def invoke(text):\n    if not text: raise ValueError\n    return text.upper()\n"
    )
    result = await run({"action": "test", "directory": str(tmp_path), "manifest": {}})
    assert result["passed"] and result["tests_run"] == 2


@pytest.mark.parametrize(
    "line",
    [
        "from extension import PrivateClass",
        "import extension as api; api.private()",
        "from __main__ import invoke",
        "smoke_result",
        "R1",
        "yield 1",
        "def test_nested(self): pass",
    ],
)
async def test_unsafe_or_placeholder_method_is_never_assembled(line):
    from t_bot.qa_suite import QaSuiteDraft

    draft = QaSuiteDraft()
    answer = response(
        draft.schema,
        ("test_happy_example", [line, "self.assertIsNotNone(extension.invoke({}))"]),
        ("test_failure_empty", ["self.assertRaises(ValueError, extension.invoke, {})"]),
    )
    with pytest.raises(BotError, match="test_happy_example"):
        await draft.check(answer)
    assert draft.source is None
    assert json.loads(draft.prompt())["retained"] == ["test_failure_empty"]


async def test_duplicate_names_cannot_hide_a_method_or_omit_failure_path():
    from t_bot.qa_suite import QaSuiteDraft

    draft = QaSuiteDraft()
    case = ("test_happy_output", ["self.assertEqual(extension.invoke('a'), 'A')"])
    with pytest.raises(BotError, match="унікальне"):
        await draft.check(response(draft.schema, case, case))
    with pytest.raises(BotError, match="test_failure_"):
        await draft.check(response(draft.schema, case))
    with pytest.raises(RoleOutputError):
        response(draft.schema, case)
    assert draft.source is None


async def test_qa_accepts_one_matching_method_header_without_nesting():
    from t_bot.qa_suite import QaSuiteDraft

    draft = QaSuiteDraft()
    body = ["def test_happy_output(self):", "    self.assertEqual(extension.invoke('a'), 'A')"]
    await draft.check(
        response(
            draft.schema,
            ("test_happy_output", body),
            ("test_failure_empty", ["self.assertRaises(ValueError, extension.invoke, {})"]),
        )
    )
    assert draft.source.count("def test_happy_output(self):") == 1
    assert "        self.assertEqual(extension.invoke('a'), 'A')" in draft.source
