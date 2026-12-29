import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from t_bot.extension_team import TeamFailure

pytestmark = pytest.mark.team


@pytest.mark.parametrize(
    "case",
    [
        "clean",
        "malformed",
        "http_503",
        "missing",
        "timeout",
        "unavailable",
        "qa_rejects",
        "pm_contract_fallback",
    ],
)
async def test_role_pipeline_http_boundary(components, settings, monkeypatch, case):
    _, extensions, _, _ = components
    team = extensions.team
    settings.extension_team_fallback_models = ["fallback"]
    settings.extension_team_stage_attempts = 2
    settings.extension_team_max_rounds = 1
    settings.model_timeout_seconds = 1 if case == "timeout" else 10
    primary = settings.default_model
    req = "Double an integer"
    spec = {
        "objective": req,
        "requirements": ["Double an integer"],
        "acceptance_criteria": ["Return the doubled value"],
        "happy_path": ["Integer input succeeds"],
        "failure_path": ["Reject strings"],
    }
    contract = {
        "input_schema": {
            "type": "object",
            "properties": {"number": {"type": "integer"}},
            "required": ["number"],
        },
        "output_schema": {
            "type": "object",
            "properties": {"doubled": {"type": "integer"}},
            "required": ["doubled"],
        },
        "example": {"number": 3},
        "example_result": {"doubled": 6},
        "success_behavior": "3 returns doubled=6",
        "error_behavior": "Reject non-integers",
    }
    url = "https://docs.python.org/3/"
    quote = "Official Python documentation"
    monkeypatch.setattr(team.web, "search", lambda *_: {"results": [{"url": url, "title": quote}]})
    models = [primary, "fallback"]
    if case == "missing":
        models.remove(primary)
    chats = []
    shows = []

    async def handler(request):
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": name} for name in models]})
        body = json.loads(request.content)
        model = body["model"]
        if path == "/api/show":
            shows.append(model)
            return httpx.Response(200, json={"capabilities": ["completion"]})
        assert path == "/api/chat"
        assert body["stream"] is False
        schema = body["format"]
        props = schema["properties"]
        chats.append((model, tuple(props)))
        if case == "unavailable" or case == "http_503" and len(chats) == 1:
            return httpx.Response(503)
        if case == "timeout" and len(chats) == 1:
            await asyncio.sleep(30)
        if case == "malformed" and len(chats) == 1:
            return httpx.Response(200, json={"message": {"content": "I am not JSON"}})
        if "queries" in props:
            result = {"queries": ["Python official documentation"]}
        elif "source_checks" in props:
            result = {
                "objective": spec["objective"],
                "source_checks": [
                    {
                        "evidence_id": props["source_checks"]["items"]["properties"]["evidence_id"][
                            "enum"
                        ][0],
                        "conclusion": "Use docs",
                    }
                ],
            }
        elif "source" in props:
            assert "# Runtime rules for Developer" in body["messages"][0]["content"]
            manifest_props = props["manifest"]["properties"]
            result = {
                "source": (
                    "def invoke(payload):\n"
                    "    if type(payload['number']) is not int:\n"
                    "        raise TypeError('Expected an integer')\n"
                    "    return {'doubled': payload['number'] * 2}\n"
                ),
                "manifest": {
                    "id": "doubler",
                    **{
                        key: manifest_props[key]["const"]
                        for key in ("input_schema", "output_schema", "example")
                    },
                },
            }
        elif "tests" in props:
            result = {
                "tests": [
                    {
                        "name": "test_happy_double",
                        "body": ["self.assertEqual(extension.invoke({'number': 3})['doubled'], 6)"],
                    },
                    {
                        "name": "test_failure_type",
                        "body": [
                            "with self.assertRaises(TypeError):",
                            "    extension.invoke({'number': 'invalid'})",
                        ],
                    },
                ],
                "notes": "Fixed fixture",
            }
        elif "requirement_checks" in props:
            result = {
                "decision": "approve",
                "findings": [],
                "requirement_checks": {
                    key: {"test": "suite.test_happy_double", "reason": "Checks 3 doubles to 6"}
                    for key in ("R1", "A1", "C1", "C2")
                },
            }
        elif "decision" in props:
            result = {"decision": "approve", "findings": []}
        elif case == "pm_contract_fallback" and "input_fields" in props:
            result = {
                "input_fields": [{"name": "number", "type": "integer", "required": True}],
                "output_fields": [{"name": "doubled", "type": "integer", "required": True}],
                "allow_extra_input": True,
                "allow_extra_output": True,
                **{
                    key: contract[key]
                    for key in ("example", "example_result", "success_behavior", "error_behavior")
                },
            }
        elif case == "pm_contract_fallback" and "tool_contract" in schema.get("required", []):
            bad = {**contract, "input_schema": {"number": "integer"}}
            result = (
                {"tool_contract": bad}
                if set(props) == {"tool_contract"}
                else {**spec, "tool_contract": bad}
            )
        else:
            result = (
                {**spec, "tool_contract": contract}
                if "tool_contract" in schema.get("required", [])
                else spec
            )
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    validate = AsyncMock(side_effect=lambda proposal: proposal)
    execute = AsyncMock(
        return_value={
            "passed": case != "qa_rejects",
            "tests_run": 2,
            "test_ids": ["suite.test_happy_double", "suite.test_failure_type"],
            "failures": ["fixture fails"] if case == "qa_rejects" else [],
        }
    )
    from t_bot.manifest import Manifest

    orig = team.roles.ollama.client
    async with httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    ) as client:
        monkeypatch.setattr(team.roles.ollama, "client", client)
        args = dict(
            request=req,
            extension_id="doubler",
            user_id=1,
            model=primary,
            developer_context="Implement",
            developer_schema={
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "manifest": Manifest.model_json_schema(),
                },
            },
            validate=validate,
            execute_tests=execute,
        )
        if case in {"unavailable", "qa_rejects"}:
            with pytest.raises(TeamFailure) as err:
                await team.run(**args)
            report = team.report(err.value.report["id"], 1)
            assert report["status"] == "failed"
            assert not any(
                e["stage"] == "SupervisorDecision" and e["data"].get("action") == "activate"
                for e in report["events"]
            )
            if case == "unavailable":
                assert [item[0] for item in chats] == [primary, "fallback"]
                execute.assert_not_awaited()
            else:
                execute.assert_awaited_once()
        else:
            result = await team.run(**args)
            report = team.report(result["team_run_id"], 1)
            assert report["status"] == "approved"
            assert report["pipeline_stage"] == 6
            assert [
                event["data"]["number"]
                for event in report["events"]
                if event["stage"] == "PipelineStage"
            ] == [1, 2, 3, 4, 5, 6]
            validate.assert_awaited_once()
            execute.assert_awaited_once()
            if case == "clean":
                assert len(chats) == 8  # No unnecessary retries or Supervisor model.

            if case == "missing":
                assert chats[0][0] == "fallback"
                assert primary not in shows
            elif case == "pm_contract_fallback":
                assert report["final_spec"]["tool_contract"]["example_result"] == {"doubled": 6}
                assert report["final_spec"]["tool_contract"]["input_schema"]["properties"] == {
                    "number": {"type": "integer"}
                }
                assert sum("input_fields" in props for _, props in chats) == 1
            elif case != "clean":
                assert [item[0] for item in chats[:2]] == [primary, "fallback"]
            assert all(
                stage in {e["stage"] for e in report["events"]}
                for stage in ("PM", "Analyst", "Developer", "QA", "Reviewer", "SupervisorDecision")
            )
        assert not extensions.records()
    monkeypatch.setattr(team.roles.ollama, "client", orig)
