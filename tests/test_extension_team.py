import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from t_bot.errors import BotError
from t_bot.extension_team import SPEC_SCHEMA, TeamFailure
from t_bot.manifest import Manifest
from t_bot.runtime import Invocation, current_invocation
from t_bot.team_agents import RoleAgents

pytestmark = pytest.mark.team
SOURCE = '''def invoke(payload: dict) -> dict:
    """Double an integer; reject other values."""
    number = payload.get("number")
    if not isinstance(number, int) or isinstance(number, bool):
        raise ValueError("Expected an integer")
    return {"doubled": number * 2}
'''
TESTS = """import unittest
import extension

class DoublingTests(unittest.TestCase):
    def test_happy_double(self):
        self.assertEqual(extension.invoke({"number": 3}), {"doubled": 6})
    def test_failure_not_integer(self):
        with self.assertRaises(ValueError):
            extension.invoke({"number": "three"})
    def test_edge_zero(self):
        self.assertEqual(extension.invoke({"number": 0}), {"doubled": 0})
"""


def artifact():
    return {
        "source": SOURCE,
        "manifest": Manifest(
            id="doubler",
            kind="tool",
            description="Double",
            example_usage="Double 3",
            input_schema={
                "type": "object",
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
            example={"number": 3},
        ).model_dump(),
    }


def spec():
    return {
        **(
            {
                name: "Double integer" if name == "objective" else ["Check behavior"]
                for name in SPEC_SCHEMA["required"]
            }
        ),
        "source_checks": [
            {
                "conclusion": "Use official documentation",
                "url": "https://docs.python.org/3/",
                "quote": "Official Python documentation",
            }
        ],
    }


def research(team, monkeypatch):
    monkeypatch.setattr(
        team.web,
        "search",
        lambda *args: {
            "results": [
                {
                    "url": "https://docs.python.org/3/library/unittest.html",
                    "title": "Official docs",
                }
            ]
        },
    )


@pytest.mark.sandbox
async def test_team_rework_routes_and_real_qa(components, monkeypatch):
    _, extensions, _, _ = components
    research(extensions.team, monkeypatch)
    calls = []
    counts = {"developer": 0, "reviewer": 0}

    async def ask(role, model, context, schema):
        calls.append(role)
        if role == "Supervisor":
            return {
                "action": "qa",
                "reason": "Repair the identified test defect",
                "evidence": [{"pointer": "/review/findings/0", "quote": "Repair concrete defect"}],
            }
        if role == "Developer":
            counts["developer"] += 1
            result = artifact()
            if counts["developer"] == 1:
                result["source"] = SOURCE.replace("number * 2}", "number * 2 + 1}")
            else:
                assert "AssertionError" in context
            return result
        if role == "QA":
            if "decision" in schema["properties"]:
                passed = json.JSONDecoder().raw_decode(context)[0]["test_results"]["passed"]
                return {"decision": "approve" if passed else "developer", "findings": []}
            return {"tests": TESTS, "notes": "Positive, invalid type and zero boundary."}
        if role == "Reviewer":
            if json.JSONDecoder().raw_decode(context)[0].get("phase") == "qa_expectations_review":
                return {"decision": "approve", "findings": []}
            counts["reviewer"] += 1
            return {
                "decision": "approve",
                "findings": ["Repair concrete defect"],
            }
        if "queries" in schema["properties"]:
            return {"queries": ["Python unittest official docs"]}
        return spec()

    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    progress = []
    result = await extensions.create(
        "Double integers", "tool", "doubler", "root", "", 1, progress=progress.append
    )
    assert [event.detail.split(".")[0] for event in progress if event.status == "rework"] == [
        "Передано Developer",
    ]
    assert counts == {"developer": 2, "reviewer": 1}
    assert calls[:4] == ["PM", "Analyst", "Analyst", "PM"]
    assert result["qa"]["passed"] and result["qa"]["tests_run"] == 3
    report = extensions.team.report(result["team_run_id"], 1)
    assert report["status"] == "active" and report["final_spec"] == spec()
    routes = [e["data"]["target"] for e in report["events"] if e["stage"] == "Rework"]
    assert routes == ["developer"]
    record = extensions.get("doubler")
    assert (extensions.directory(record.manifest) / "tests.py").read_text() == TESTS
    assert await extensions.invoke(record, {"number": -2}, 1) == {"doubled": -4}


async def test_team_exhaustion_keeps_artifacts_without_activation(
    components, settings, monkeypatch
):
    _, extensions, _, _ = components
    settings.extension_team_max_rounds = 2
    research(extensions.team, monkeypatch)

    async def ask(role, model, context, schema):
        if role == "Developer":
            return artifact()
        if role == "QA" and "tests" in schema["properties"]:
            return {"tests": TESTS, "notes": "Tests"}
        if role in {"QA", "Reviewer"}:
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        return spec()

    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    validate = AsyncMock(side_effect=lambda candidate: candidate)
    execute = AsyncMock(return_value={"passed": False, "failures": ["Wrong answer"]})
    with pytest.raises(TeamFailure) as failed:
        await extensions.team.run(
            request="Double",
            extension_id="doubler",
            user_id=1,
            model="fake",
            developer_context="Implement",
            developer_schema={},
            validate=validate,
            execute_tests=execute,
        )
    report = extensions.team.report(failed.value.report["id"], 1)
    assert report["status"] == "failed" and report["candidate"] == artifact()
    assert report["tests"] == TESTS and not extensions.records()
    assert execute.await_count == 2
    assert not (extensions.team.directory / report["id"] / "artifacts").exists()
    artifacts = settings.extensions_dir / "doubler"
    assert artifacts.is_dir()
    assert report["artifact_heads"]["execution"]["inputs"] == {
        name: report["artifact_heads"][name]["id"]
        for name in ("specification", "candidate", "tests")
    }
    for role in (
        "pm_draft",
        "analyst_plan",
        "analyst_revision",
        "pm_final",
        "developer",
        "qa_write",
        "qa_triage",
    ):
        assert f"role:{role}" in report["artifact_heads"]
    assert (artifacts / "extension.py").read_text() == SOURCE
    assert (artifacts / "tests.py").read_text() == TESTS
    assert {path.name for path in artifacts.iterdir()} == {
        "specification.md",
        "extension.py",
        "manifest.json",
        "tests.py",
    }
    assert any(
        event["stage"] == "QAExecution" and not event["data"]["passed"]
        for event in report["events"]
    )
    files = [path.read_bytes() for path in artifacts.iterdir()]
    assert len(files) == len(set(files))
    assert "approval" not in report["artifact_heads"]
    with pytest.raises(BotError):
        extensions.team.report(report["id"], 99)


async def test_team_fallback_and_restart_recovery(components, settings, monkeypatch):
    runtime, extensions, _, _ = components
    settings.extension_team_fallback_models = ["fallback"]
    ask = AsyncMock(side_effect=BotError("PRIVATE_PROVIDER_DETAIL"))
    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    token = current_invocation.set(Invocation(1, 5, 123))
    try:
        result = await runtime.create_extension("Double integer", "tool", "doubler")
    finally:
        current_invocation.reset(token)
    assert result["status"] == "not_activated" and result["team_run_id"]
    notices = [row["text"] for row in runtime.store.connection.execute("SELECT text FROM outbox")]
    assert any("Спроба 2/2" in text and "fallback" in text for text in notices)
    assert "не вдалося" in notices[-1] and "PRIVATE_PROVIDER_DETAIL" not in "\n".join(notices)
    assert [c.args[1] for c in ask.call_args_list] == ["gemma4:12b", "fallback"]
    report = extensions.team.report(result["team_run_id"], 1)
    assert report["status"] == "failed" and "PM" in report["error"]
    report["status"] = "running"
    await extensions.team.save(report)
    await extensions.team.recover()
    assert extensions.team.report(report["id"], 1)["status"] == "interrupted"


async def test_team_cancellation_persists_report(components, monkeypatch):
    _, extensions, _, _ = components
    started = asyncio.Event()

    async def ask(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    progress = []
    task = asyncio.create_task(
        extensions.create("Double", "tool", "doubler", "root", "", 1, progress=progress.append)
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert extensions.team.reports(1)[0]["status"] == "cancelled"
    assert progress[-1].status == "cancelled"


async def test_roles_run_through_adk():
    client = type("Client", (), {})()
    expected = {key: value for key, value in spec().items() if key in SPEC_SCHEMA["properties"]}
    client.generate = AsyncMock(return_value=json.dumps(expected))
    result = await RoleAgents(client).ask("PM", "fake", "User task", SPEC_SCHEMA)
    assert result == expected
    assert "project manager" in client.generate.call_args.args[1]


@pytest.mark.sandbox
async def test_qa_requires_cases_and_uses_separate_workspace(components, settings, tmp_path):
    _, _, sandbox, _ = components
    settings.filesystem_root.mkdir()
    directory = tmp_path / "qa_source"
    directory.mkdir()
    (directory / "extension.py").write_text(SOURCE)
    isolated_test = """
    def test_edge_isolated_workspace(self):
        from pathlib import Path
        Path("qa_created.txt").write_text("test artifact")
        self.assertTrue(Path("qa_created.txt").is_file())
"""
    (directory / "tests.py").write_text(TESTS + isolated_test)
    result = await sandbox.execute(directory, artifact()["manifest"], "test", {})
    assert result["passed"] and result["tests_run"] == 4
    assert not (settings.filesystem_root / "qa_created.txt").exists()
    (directory / "tests.py").write_text("import unittest\nclass Empty(unittest.TestCase): pass")
    result = await sandbox.execute(directory, artifact()["manifest"], "test", {})
    assert not result["passed"] and not any(result["coverage"].values())


async def test_team_timeout_is_reported_and_bad_checkpoints_do_not_break_recovery(
    components, settings, monkeypatch
):
    _, extensions, _, _ = components
    settings.extension_team_timeout_seconds = 1

    async def stall(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(extensions.team.roles, "ask", stall)
    with pytest.raises(TeamFailure) as failed:
        await extensions.create("Double", "tool", "doubler", "root", "", 1)
    report = extensions.team.report(failed.value.report["id"], 1)
    assert report["status"] == "failed" and "час" in report["error"]
    assert not list((settings.extensions_dir / "doubler").glob("*"))
    run = extensions.team.directory / report["id"]
    assert list(run.iterdir()) == [run / "report.json"]
    directory = extensions.team.directory / ("a" * 32)
    directory.mkdir()
    (directory / "report.json").write_text("not JSON")
    await extensions.team.recover()
    assert len(extensions.team.reports(1)) == 1


async def test_restart_recovers_activation_commit_before_final_checkpoint(components):
    import hashlib
    from uuid import uuid4

    _, extensions, _, _ = components
    candidate = artifact()
    report = {
        "id": uuid4().hex,
        "extension_id": "doubler",
        "user_id": 1,
        "status": "approved",
        "stage": "completed",
        "candidate": candidate,
    }
    await extensions.team.save(report)
    digest = hashlib.sha256(candidate["source"].encode()).hexdigest()
    await extensions.team.recover({("doubler", report["id"]): digest})
    assert extensions.team.report(report["id"], 1)["status"] == "active"


async def test_qa_rejects_syntactically_invalid_python_before_execution():
    from t_bot.extension_team import QA_SCHEMA

    client = type("Client", (), {})()
    client.generate = AsyncMock(return_value=json.dumps({"tests": ["**def bad(:**"], "notes": ""}))
    with pytest.raises(BotError, match="невалідний Python"):
        await RoleAgents(client).ask("QA", "fake", "Write tests", QA_SCHEMA)


async def test_build_commands_work_without_ollama_and_keep_user_boundary(
    components, settings, store
):
    from uuid import uuid4

    from t_bot.jobs import Jobs
    from t_bot.telegram import TelegramAdapter

    runtime, extensions, _, control = components
    report = {
        "id": uuid4().hex,
        "user_id": 1,
        "extension_id": "doubler",
        "status": "failed",
        "stage": "PM",
        "error": "Offline",
        "events": [],
    }
    await extensions.team.save(report)
    adapter = TelegramAdapter(
        settings, store, runtime.ollama, extensions, Jobs(settings, store, runtime), control
    )
    assert report["id"] in await adapter.command("/builds", 1, 5)
    adapter.send_file = AsyncMock()
    assert "Offline" in await adapter.command("/build " + report["id"], 1, 5)
    settings.allowed_user_ids = set()
    with pytest.raises(BotError):
        await adapter.command("/build " + report["id"], 99, 5)


async def test_team_discovers_installed_coder_fallback(components, monkeypatch):
    _, extensions, _, _ = components
    research(extensions.team, monkeypatch)
    calls = []
    monkeypatch.setattr(
        extensions.team.roles.ollama,
        "models",
        AsyncMock(
            return_value=[
                "embeddinggemma:latest",
                "other-chat",
                "qwen3-coder:30b",
            ]
        ),
    )

    async def ask(role, model, context, schema):
        calls.append((role, model))
        if len(calls) == 1:
            raise BotError("Invalid response")
        if role == "Developer":
            return artifact()
        if "tests" in schema["properties"]:
            return {"tests": TESTS, "notes": "Tests"}
        if "decision" in schema["properties"]:
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        return spec()

    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    result = await extensions.team.run(
        request="Double",
        extension_id="doubler",
        user_id=1,
        model="primary",
        developer_context="Implement",
        developer_schema={},
        validate=AsyncMock(side_effect=lambda candidate: candidate),
        execute_tests=AsyncMock(return_value={"passed": True, "tests_run": 3}),
    )
    assert calls[:2] == [("PM", "primary"), ("PM", "qwen3-coder:30b")]
    assert result["qa"]["passed"]


async def test_root_returns_team_result_without_second_model_call(components, monkeypatch):
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    runtime, _, _, _ = components
    monkeypatch.setattr(runtime.ollama, "require_model", AsyncMock())

    class CallingModel(BaseLlm):
        calls: int = 0

        async def generate_content_async(self, llm_request, stream=False):
            self.calls += 1
            assert self.calls == 1, "Team completion must not request a model summary"
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="create_extension",
                                args={
                                    "request": "Double",
                                    "kind": "tool",
                                    "extension_id": "doubler",
                                },
                            ),
                        )
                    ],
                )
            )

    model = CallingModel(model="fake")
    monkeypatch.setattr(runtime, "model", lambda name: model)

    async def create_extension(request: str, kind: str, extension_id: str) -> dict:
        return {
            "status": "active",
            "manifest": {"id": "doubler", "version": 1},
            "team_run_id": "a" * 32,
            "qa": {"tests_run": 3},
            "usage": "Double an integer",
        }

    monkeypatch.setattr(runtime.admin, "create_extension", create_extension)
    result = await runtime.run(1, 5, 7, "Create doubler")
    assert "Створено doubler" in result and "QA: 3" in result
    assert model.calls == 1


async def test_report_recovery_tolerates_an_incomplete_candidate(components):
    _, extensions, _, _ = components
    report = {
        "id": "a" * 32,
        "extension_id": "sample",
        "user_id": 1,
        "status": "approved",
        "stage": "activation",
        "candidate": None,
    }
    await extensions.team.save(report)
    await extensions.team.recover({})
    assert extensions.team.report(report["id"], 1)["status"] == "interrupted"


@pytest.mark.parametrize(
    ("case", "calls", "recovered"),
    [
        ("success", 24, True),
        ("repeated_failure", 24, False),
        ("sandbox_unavailable", 24, False),
        ("no_budget", 9, False),
        ("disabled", 24, False),
    ],
)
async def test_recovery_keeps_working_code_after_executed_qa_failure(
    components, settings, monkeypatch, case, calls, recovered
):
    _, extensions, _, _ = components
    team = extensions.team
    settings.extension_team_recovery_enabled = case != "disabled"
    settings.extension_team_max_rounds = 1
    settings.extension_team_max_calls = calls
    settings.extension_team_fallback_models = ["fallback"]
    research(team, monkeypatch)
    developers = []
    qa_feedback = "Expected 6, received 7"

    async def ask(role, model, context, schema):
        fields = schema["properties"]
        if role == "Developer":
            developers.append((model, context))
            if len(developers) == 1:
                return {**artifact(), "source": SOURCE.replace("number * 2}", "number * 2 + 1}")}
            assert model == "fallback"
            assert qa_feedback in context
            assert "number * 2 + 1" in context
            return artifact()
        if role == "QA" and "tests" in fields:
            assert len(developers) == 1, "Recovery must reuse the failing QA suite"
            return {"tests": TESTS, "notes": "Expected behavior"}
        if role in {"QA", "Reviewer"}:
            return {"decision": "approve", "findings": []}
        if "queries" in fields:
            return {"queries": ["Python docs"]}
        result = spec()
        if "source_checks" not in fields:
            result.pop("source_checks")
        return result

    async def execute(candidate, tests):
        assert tests == TESTS
        if case == "sandbox_unavailable":
            return {"passed": False, "target": "qa", "feedback": "Sandbox unavailable"}
        if case == "repeated_failure" or candidate["source"] != SOURCE:
            return {"passed": False, "tests_run": 3, "failures": [qa_feedback]}
        return {
            "passed": True,
            "tests_run": 3,
            "failures": [],
            "errors": [],
            "skipped": [],
        }

    monkeypatch.setattr(team.roles, "ask", ask)
    args = dict(
        request="Double a number",
        extension_id="doubler",
        user_id=1,
        model="primary",
        developer_context="Implement",
        developer_schema={"properties": {}},
        validate=AsyncMock(side_effect=lambda candidate: candidate),
        execute_tests=execute,
    )
    if recovered:
        result = await team.run(**args)
        report = team.report(result["team_run_id"], 1)
        assert report["candidate"]["source"] == SOURCE
        assert report["status"] == "approved"
        heads = report["artifact_heads"]
        assert heads["approval"]["inputs"]["candidate"] == heads["candidate"]["id"]
        assert heads["approval"]["inputs"]["execution"] == heads["execution"]["id"]
        assert heads["execution"]["inputs"]["candidate"] == heads["candidate"]["id"]
        directory = team.settings.extensions_dir / "doubler"
        assert (directory / "extension.py").read_text() == SOURCE
        assert list(directory.glob("*extension.py")) == [directory / "extension.py"]
    else:
        with pytest.raises(TeamFailure) as failed:
            await team.run(**args)
        report = team.report(failed.value.report["id"], 1)
        assert report["status"] == "failed"
    should_retry = case in {"success", "repeated_failure"}
    assert len(developers) == (2 if should_retry else 1)
    assert sum(event["stage"] == "Recovery" for event in report["events"]) == int(should_retry)
    assert not extensions.records()


@pytest.mark.parametrize(
    ("execution", "expected_tail"),
    [
        ({"passed": True, "tests_run": 3}, ["execute", "triage", "review"]),
        ({"passed": False, "tests_run": 3}, ["execute", "triage"]),
        ({"passed": False, "target": "qa"}, ["execute"]),
    ],
    ids=["await-review", "failed-tests-cannot-approve", "invalid-test-suite-skips-triage"],
)
async def test_team_gates_review_and_approval_on_test_execution(
    components, settings, monkeypatch, execution, expected_tail
):
    _, extensions, _, _ = components
    team = extensions.team
    settings.extension_team_max_rounds = 1
    research(team, monkeypatch)
    stages = []

    async def ask(role, model, context, schema):
        fields = schema["properties"]
        if role == "Developer":
            return artifact()
        if role == "QA":
            if "tests" in fields:
                return {"tests": TESTS, "notes": "Independent tests"}
            stages.append("triage")
            assert json.JSONDecoder().raw_decode(context)[0]["test_results"] == execution
            return {"decision": "approve", "findings": []}
        if role == "Reviewer":
            stages.append("review")
            return {"decision": "approve", "findings": []}
        if "queries" in fields:
            return {"queries": ["Python docs"]}
        return spec()

    async def execute(candidate, tests):
        stages.append("execute")
        assert tests == TESTS
        return execution

    async def run_team():
        return await team.run(
            request="Double",
            extension_id="doubler",
            user_id=1,
            model="fake",
            developer_context="Implement",
            developer_schema={"properties": {}},
            validate=AsyncMock(side_effect=lambda candidate: candidate),
            execute_tests=execute,
        )

    monkeypatch.setattr(team.roles, "ask", ask)
    if execution["passed"]:
        result = await run_team()
        report = team.report(result["team_run_id"], 1)
        assert report["status"] == "approved"
    else:
        with pytest.raises(TeamFailure) as failure:
            await run_team()
        report = failure.value.report
        assert report["status"] == "failed"

    assert stages == expected_tail
    assert any(event["stage"] == "QAExecution" for event in report["events"])
    assert not extensions.records()  # Approval is not activation.


@pytest.mark.parametrize("interrupted", [False, True], ids=["install-error", "cancelled"])
async def test_activation_records_failure_on_the_approved_build(
    components, monkeypatch, interrupted
):
    _, extensions, _, _ = components
    build_id = "a" * 32
    candidate = artifact()
    await extensions.team.save(
        {
            "id": build_id,
            "extension_id": "doubler",
            "user_id": 1,
            "status": "approved",
            "stage": "completed",
            "candidate": candidate,
        }
    )
    monkeypatch.setattr(
        extensions.team,
        "run",
        AsyncMock(return_value={"team_run_id": build_id, "candidate": candidate, "tests": TESTS}),
    )
    error = asyncio.CancelledError() if interrupted else BotError("Could not install")
    install = AsyncMock(side_effect=error)
    monkeypatch.setattr(extensions, "install", install)
    progress = []

    with pytest.raises(asyncio.CancelledError if interrupted else TeamFailure):
        await extensions.create(
            "Double", "tool", "doubler", "root", "", 1, progress=progress.append
        )

    report = extensions.team.report(build_id, 1)
    assert report["status"] == ("cancelled" if interrupted else "failed")
    assert report["stage"] == "activation"
    assert report["candidate"] == candidate
    assert [record["id"] for record in extensions.team.reports(1)] == [build_id]
    assert progress[-1].phase == "activation" and progress[-1].status == report["status"]
    assert not extensions.records()
    install.assert_awaited_once()


@pytest.mark.parametrize("rework_target", ["qa", "pm"])
async def test_rework_preserves_or_resets_the_suite_at_the_correct_boundary(
    components, settings, monkeypatch, rework_target
):
    _, extensions, _, _ = components
    team = extensions.team
    settings.extension_team_max_rounds = 2
    research(team, monkeypatch)
    development_contexts = []
    previous_suites = []
    pm_revisions = []
    executions = []

    async def ask(role, model, context, schema):
        fields = schema["properties"]
        if role == "Developer":
            development_contexts.append(context)
            return artifact()
        data = json.JSONDecoder().raw_decode(context)[0] if context.startswith("{") else {}
        if role == "PM" and "current_spec" in data:
            pm_revisions.append(data)
            return {**spec(), "acceptance": ["Verify doubling an integer exactly"]}
        if role == "QA" and "tests" in fields:
            previous_suites.append(data["previous_tests"])
            return {"tests": TESTS, "notes": "Independent suite"}
        if role == "QA":
            decision = "approve" if data["test_results"]["passed"] else rework_target
            return {"decision": decision, "findings": []}
        if role == "Reviewer":
            return {"decision": "approve", "findings": []}
        if "queries" in fields:
            return {"queries": ["Python docs"]}
        return spec()

    async def execute(candidate, tests):
        executions.append(candidate["source"])
        return {"passed": len(executions) == 2, "tests_run": 3, "failures": []}

    monkeypatch.setattr(team.roles, "ask", ask)
    result = await team.run(
        request="Double",
        extension_id="doubler",
        user_id=1,
        model="fake",
        developer_context="Implement",
        developer_schema={"properties": {}},
        validate=AsyncMock(side_effect=lambda candidate: candidate),
        execute_tests=execute,
    )

    report = team.report(result["team_run_id"], 1)
    assert report["status"] == "approved"
    assert [
        event["data"]["target"] for event in report["events"] if event["stage"] == "Rework"
    ] == [rework_target]
    assert previous_suites == ["", "" if rework_target == "pm" else TESTS]
    assert len(development_contexts) == (2 if rework_target == "pm" else 1)
    assert len(pm_revisions) == int(rework_target == "pm")
    assert executions == [SOURCE, SOURCE]


@pytest.mark.parametrize(
    ("native", "recovery_passes"),
    [
        pytest.param(False, True, id="offline-recovery-activates"),
        pytest.param(False, False, id="offline-failed-recovery-keeps-previous"),
        pytest.param(True, True, marks=pytest.mark.sandbox, id="native-qa-and-invocation"),
    ],
)
async def test_recovery_reuses_qa_and_only_publishes_an_approved_version(
    components, settings, monkeypatch, native, recovery_passes
):
    _, extensions, sandbox, _ = components
    team = extensions.team
    settings.extension_team_recovery_enabled = True
    settings.extension_team_max_rounds = 1
    settings.extension_team_max_calls = 24
    settings.extension_team_fallback_models = ["fallback"]
    research(team, monkeypatch)

    if not native:

        async def simulate_sandbox(
            directory, manifest, action, payload, *, verified_source=None, **kwargs
        ):
            assert directory == settings.extensions_dir / "doubler"
            if action == "test":
                assert extensions.verified_source(previous, directory) == SOURCE.encode()
            source = (
                verified_source.decode()
                if verified_source is not None
                else (directory / "extension.py").read_text()
            )
            incorrect = "+ 1" in source
            if action == "test":
                assert (directory / "tests.py").read_text() == TESTS
                return {
                    "passed": not incorrect,
                    "tests_run": 3,
                    "failures": ["Expected 6, got 7"] if incorrect else [],
                    "errors": [],
                }
            if action == "validate":
                return {"doubled": 2 * manifest["example"]["number"] + int(incorrect)}
            assert action == "invoke"
            return {"doubled": 2 * payload["number"] + int(incorrect)}

        monkeypatch.setattr(sandbox, "execute", simulate_sandbox)

    previous = await extensions.install(Manifest.model_validate(artifact()["manifest"]), SOURCE, 1)
    developer_models = []
    qa_writes = 0
    recovery_prompts = []

    async def ask(role, model, context, schema):
        nonlocal qa_writes
        fields = schema["properties"]
        if role == "Developer":
            developer_models.append(model)
            if len(developer_models) == 1:
                assert SOURCE in context
            else:
                assert SOURCE not in context
            proposal = artifact()
            proposal["manifest"].update(model="primary")
            if len(developer_models) == 1 or not recovery_passes:
                proposal["source"] = SOURCE.replace("number * 2}", "number * 2 + 1}")
            else:
                assert context.count("number * 2 + 1") == 1
                recovery_prompts.append(context)
            return proposal
        if role == "QA" and "tests" in fields:
            qa_writes += 1
            return {"tests": TESTS, "notes": "Independent happy, failure and boundary tests"}
        if role == "QA":
            execution = json.JSONDecoder().raw_decode(context)[0]["test_results"]
            return {"decision": "approve" if execution["passed"] else "developer", "findings": []}
        if role == "Reviewer":
            return {"decision": "approve", "findings": []}
        if "queries" in fields:
            return {"queries": ["Python docs"]}
        return spec()

    monkeypatch.setattr(team.roles, "ask", ask)
    if recovery_passes:
        result = await extensions.create("Double integers", "tool", "doubler", "root", "primary", 1)
        report = team.report(result["team_run_id"], 1)
        assert result["status"] == "active"
    else:
        with pytest.raises(TeamFailure) as failure:
            await extensions.create("Double integers", "tool", "doubler", "root", "primary", 1)
        report = team.report(failure.value.report["id"], 1)

    assert developer_models == ["primary", "fallback"] and qa_writes == 1
    outcomes = [event["data"] for event in report["events"] if event["stage"] == "QAExecution"]
    assert [outcome["passed"] for outcome in outcomes] == [False, recovery_passes]
    if recovery_passes:
        assert outcomes[0]["failures"]
        assert json.dumps(outcomes[0]["failures"], ensure_ascii=False) in recovery_prompts[0]
    assert all(outcome["tests_run"] == 3 for outcome in outcomes)
    assert report["tests"] == TESTS
    active = extensions.get("doubler")
    assert (active != previous) == recovery_passes
    assert report["status"] == ("active" if recovery_passes else "failed")
    stages = [
        event["data"]["number"] for event in report["events"] if event["stage"] == "PipelineStage"
    ]
    assert stages == list(range(1, 8 if recovery_passes else 7))
    assert report["pipeline_stage"] == stages[-1]
    assert await extensions.invoke(active, {"number": 5}, 1) == {"doubled": 10}
    if recovery_passes:
        assert (extensions.directory(active.manifest) / "tests.py").read_text() == TESTS
    else:
        assert extensions.records(active_only=False) == [previous]


async def test_telegram_spec_edits_replace_model_requirements_before_development(
    components, settings, store, monkeypatch
):
    from t_bot.jobs import Jobs
    from t_bot.telegram import TelegramAdapter

    runtime, extensions, _, control = components
    adapter = TelegramAdapter(
        settings, store, runtime.ollama, extensions, Jobs(settings, store, runtime), control
    )
    runtime.admin.approvals = adapter.approvals
    research(extensions.team, monkeypatch)
    calls = []
    notices = asyncio.Queue()
    notify = store.notify

    def capture(chat_id, text):
        notify(chat_id, text)
        if text.startswith("ТЗ ·"):
            notices.put_nowait(text)

    async def ask(role, model, context, schema):
        if role == "Developer":
            calls.append(context)
            raise BotError("Stop after inspecting Developer input")
        if "queries" in schema["properties"]:
            return {"queries": ["Python unittest official docs"]}
        return {**spec(), "requirements": ["search_web"]}

    monkeypatch.setattr(store, "notify", capture)
    monkeypatch.setattr(extensions.team.roles, "ask", ask)
    token = current_invocation.set(Invocation(1, 5, 77, original_text="Double an integer"))
    try:
        task = asyncio.create_task(
            runtime.create_extension("Double via search_web", "tool", "doubler")
        )
    finally:
        current_invocation.reset(token)
    try:
        first = await asyncio.wait_for(notices.get(), 3)
        assert "Double an integer" in first and "search_web" in first
        code = first.split("/approve ")[1].split()[0]
        assert not calls
        with pytest.raises(BotError):
            await adapter.command(f"/approve {code}", 1, 6)
        settings.allowed_user_ids = {1, 2}
        with pytest.raises(BotError):
            await adapter.command(f"/approve {code}", 2, 5)
        await adapter.command(f"/edit_spec {code} 2 Multiply locally\nReturn integer", 1, 5)
        second = await asyncio.wait_for(notices.get(), 3)
        assert "search_web" not in second and "Return integer" in second
        assert not calls
        with pytest.raises(BotError):
            await adapter.command(f"/approve {code}", 1, 5)
        latest = second.split("/approve ")[1].split()[0]
        await adapter.command(f"/approve {latest}", 1, 5)
        result = await asyncio.wait_for(task, 5)
        assert calls and all("Multiply locally" in c and "search_web" not in c for c in calls)
        report = extensions.team.report(result["team_run_id"], 1)
        assert report["final_spec"]["requirements"] == ["Multiply locally", "Return integer"]
        assert not adapter.approvals.pending
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_spec_timeout_discards_approval_code(store, monkeypatch):
    from t_bot.spec_approval import SpecApprovals

    monkeypatch.setattr("t_bot.spec_approval.APPROVAL_SECONDS", 0)
    approvals = SpecApprovals(store)
    with pytest.raises(BotError, match="Час погодження"):
        await approvals.review(1, 5, 77, "doubler", "Double", spec())
    assert not approvals.pending


async def test_cancel_during_spec_review_invalidates_pending_decision(store, monkeypatch):
    from t_bot.spec_approval import SpecApprovals

    approvals = SpecApprovals(store)
    delivered = asyncio.Event()
    monkeypatch.setattr(store, "notify", lambda chat, text: delivered.set())
    task = asyncio.create_task(approvals.review(1, 5, 77, "doubler", "Double", spec()))
    await asyncio.wait_for(delivered.wait(), 1)
    code = next(iter(approvals.pending))
    with pytest.raises(BotError):
        approvals.respond("/edit_spec", f"/edit_spec {code} 2 " + "x" * 1001, 1, 5)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(BotError):
        approvals.respond("/approve", f"/approve {code}", 1, 5)
