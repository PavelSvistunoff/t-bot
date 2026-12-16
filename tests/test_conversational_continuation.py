from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from test_extension_team import TESTS, artifact, research, spec

from t_bot.continuation import ContinuationTool

pytestmark = pytest.mark.team


def tool_call(name, args):
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
        )
    )


def declarations(request):
    return {
        declaration.name
        for tool in request.config.tools or []
        for declaration in (getattr(tool, "function_declarations", None) or [])
    }


@pytest.mark.parametrize(
    ("case", "native"),
    [
        ("finish", False),
        ("create_only", False),
        ("prior_action", False),
        ("group", False),
        ("abstains", False),
        pytest.param("finish", True, marks=pytest.mark.sandbox, id="native-offline-worker"),
    ],
)
async def test_original_task_continues_only_through_new_verified_tool(
    components, store, monkeypatch, case, native
):
    runtime, extensions, sandbox, _ = components
    research(extensions.team, monkeypatch)
    monkeypatch.setattr(runtime.ollama, "require_model", AsyncMock())
    dispatches = []

    async def simulate_sandbox(directory, manifest, action, payload, **kwargs):
        if action == "test":
            assert (directory / "tests.py").read_text() == TESTS
            return {"passed": True, "tests_run": 3}
        if action == "validate":
            return {"doubled": 2 * manifest["example"]["number"]}
        assert action == "invoke" and kwargs["offline"] is True
        dispatches.append(payload["number"])
        return {"doubled": 2 * payload["number"]}

    async def scripted_roles(role, model, context, schema):
        if role == "Developer":
            candidate = artifact()
            candidate["manifest"]["model"] = runtime.settings.default_model
            return candidate
        if role == "QA" and "tests" in schema["properties"]:
            return {"tests": TESTS, "notes": "Happy, invalid, edge"}
        if role in {"QA", "Reviewer"}:
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        return spec()

    if not native:
        monkeypatch.setattr(sandbox, "execute", simulate_sandbox)
    monkeypatch.setattr(extensions.team.roles, "ask", scripted_roles)

    class ScriptedModel(BaseLlm):
        calls: int = 0

        async def generate_content_async(self, llm_request, stream=False):
            self.calls += 1
            if self.calls == 1 and case == "prior_action":
                yield tool_call("create_directory", {"path": "already-created"})
                return
            if "create_extension" in declarations(llm_request):
                yield tool_call(
                    "create_extension",
                    {
                        "request": "Double integers",
                        "kind": "tool",
                        "extension_id": "doubler",
                        "continue_task": case != "create_only",
                    },
                )
                return

            assert declarations(llm_request) == {"doubler"}
            assert any(
                "Збільш число удвічі" in (part.text or "")
                for content in llm_request.contents
                for part in (content.parts or [])
            )
            if case == "abstains":
                yield LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text="Зроблено")])
                )
            elif self.calls == 2:
                yield tool_call("doubler", {"number": 7})
            elif self.calls == 3:
                # Even if the continuation model proposes the action again, execute it once.
                yield tool_call("doubler", {"number": 8})
            else:
                yield LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text="14")])
                )

    model = ScriptedModel(model="offline-fixture")
    monkeypatch.setattr(runtime, "model", lambda _name: model)
    response = await runtime.run(1, -1 if case == "group" else 1, 101, "Збільш число удвічі: 7")

    assert "Створено doubler v1" in response
    assert extensions.get("doubler").manifest.version == 1
    assert len(extensions.records(active_only=False)) == 1
    if case == "finish":
        if not native:
            assert dispatches == [7]
        assert '"doubled": 14' in response
        count = store.connection.execute(
            "SELECT COUNT(*) FROM audit WHERE action='extension.invoke' AND details='doubler'"
        ).fetchone()[0]
        assert count == 1
    else:
        assert dispatches == []
    if case == "prior_action":
        assert "попередні дії могли вже змінити стан" in response
        assert (runtime.settings.filesystem_root / "already-created").is_dir()
    elif case == "create_only":
        assert "з наступного повідомлення" in response
    elif case == "group":
        assert "у приватному чаті" in response
    elif case == "abstains":
        assert "дію не виконано" in response
        assert "Зроблено" not in response


async def test_continuation_failure_never_becomes_a_second_execution():
    tool = SimpleNamespace(
        name="fixture",
        description="fixture",
        run_async=AsyncMock(return_value={"error": "synthetic failure"}),
    )
    target = ContinuationTool(tool)
    await target.run_async(args={}, tool_context=None)
    result = await target.run_async(args={}, tool_context=None)
    assert result.get("error")
    assert "synthetic failure" in target.report()
    tool.run_async.assert_awaited_once()


async def test_new_subagent_can_read_but_not_mutate_host_in_continuation(components, monkeypatch):
    runtime, extensions, sandbox, _ = components
    research(extensions.team, monkeypatch)
    monkeypatch.setattr(runtime.ollama, "require_model", AsyncMock())
    calls = []

    async def simulated_sandbox(directory, manifest, action, payload, **kwargs):
        if action == "test":
            return {"passed": True, "tests_run": 3}
        assert action == "validate"
        return {
            "name": "proofreader",
            "description": "Proofread notes",
            "instruction": "Proofread.",
        }

    async def roles(role, model, context, schema):
        if role == "Developer":
            proposal = artifact()
            proposal["manifest"].update(
                id="proofreader", kind="subagent", model="text-model", entrypoint="build_agent"
            )
            proposal["source"] = "def build_agent():\n    return None\n"
            return proposal
        if role == "QA" and "tests" in schema["properties"]:
            return {"tests": TESTS, "notes": "Scripted boundary"}
        if role in {"QA", "Reviewer"}:
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        return spec()

    class Model(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            tools = declarations(llm_request)
            calls.append((self.model, tools))
            if self.model == "text-model":
                assert tools == {"list_files", "read_file"}
                yield LlmResponse(
                    content=types.Content(
                        role="model", parts=[types.Part(text="Виправлено описку.")]
                    )
                )
            elif "create_extension" in tools:
                yield tool_call(
                    "create_extension",
                    {
                        "request": "Proofread notes",
                        "kind": "subagent",
                        "extension_id": "proofreader",
                        "model": "text-model",
                        "continue_task": True,
                    },
                )
            elif len(calls) == 2:
                assert tools == {"proofreader"}
                yield tool_call("proofreader", {"request": "Виправ описку в тексті."})
            else:
                yield LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text="Готово.")])
                )

    monkeypatch.setattr(extensions.team.roles, "ask", roles)
    monkeypatch.setattr(sandbox, "execute", simulated_sandbox)
    monkeypatch.setattr(runtime, "model", lambda name: Model(model=name))
    result = await runtime.run(1, 1, 110, "Виправ описку в тексті.")
    assert "Створено proofreader" in result
    assert "Виправлено описку." in result
    assert len([name for name, _ in calls if name == "text-model"]) == 1


async def test_continuation_will_not_run_a_replaced_or_disabled_capability():
    from t_bot.errors import BotError

    tool = SimpleNamespace(name="fixture", description="fixture", run_async=AsyncMock())

    def verify():
        raise BotError("Version no longer active")

    target = ContinuationTool(tool, verify)
    await target.run_async(args={}, tool_context=None)
    tool.run_async.assert_not_awaited()
    assert "Version no longer active" in target.report()
