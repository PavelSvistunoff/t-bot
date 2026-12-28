from unittest.mock import AsyncMock

import pytest

from t_bot.extensions import ExtensionRecord
from t_bot.manifest import Manifest


@pytest.mark.parametrize(
    "caller_has_fixed_lists", [False, True], ids=["defaults", "explicit-empty"]
)
async def test_generation_schema_and_validation_share_caller_owned_fields(
    components, monkeypatch, caller_has_fixed_lists
):
    _, extensions, sandbox, _ = components
    chart_input = {"type": "object", "additionalProperties": {"type": "integer"}}
    producer = Manifest(
        id="letter_counts",
        kind="tool",
        version=1,
        description="Count letters",
        example_usage="Count letters in text",
        output_schema={"type": "object", "properties": {"char_frequency": chart_input}},
    )
    monkeypatch.setattr(
        extensions, "get", lambda extension_id: ExtensionRecord(manifest=producer, digest="digest")
    )
    monkeypatch.setattr(sandbox, "prepare_dependencies", AsyncMock(return_value=[]))
    smoke = AsyncMock(return_value={"count": 3})
    monkeypatch.setattr(extensions.validation, "validate_source", smoke)
    accepted = {}
    approved_build_id = "a" * 32

    async def run_team(*, developer_context, developer_schema, validate, model, **kwargs):
        manifest_fields = developer_schema["properties"]["manifest"]["properties"]
        expected_schema = {
            "type": "object",
            "properties": {"char_frequency": chart_input},
            "required": ["char_frequency"],
            "additionalProperties": True,
        }
        assert manifest_fields["input_schema"] == {"const": expected_schema}
        for name in ("permissions", "dependencies"):
            assert ("const" in manifest_fields[name]) == caller_has_fixed_lists
        assert "Producer output schema" in developer_context
        assert ("Required dependencies are fixed by the caller: []." in developer_context) == (
            caller_has_fixed_lists
        )
        proposal = {
            "manifest": Manifest(
                id="consumer",
                kind="tool",
                version=1,
                model=model,
                description="Use letter counts",
                example_usage="Show letter counts",
                input_schema={"type": "object"},
                permissions=["network"],
                dependencies=["httpx==0.28.1"],
            ).model_dump(),
            "source": (
                'def invoke(payload):\n    """Return a test result."""\n    return {"count": 3}\n'
            ),
        }
        accepted.update(await validate(proposal))
        await extensions.team.save(
            {
                "id": approved_build_id,
                "extension_id": "consumer",
                "user_id": 1,
                "status": "approved",
                "stage": "completed",
                "candidate": accepted,
            }
        )
        return {
            "team_run_id": approved_build_id,
            "candidate": accepted,
            "tests": "test suite",
            "qa": {"passed": True},
            "review": {"decision": "approve"},
        }

    async def install(manifest, source, user_id, *, tests):
        return ExtensionRecord(manifest=manifest, digest="digest")

    monkeypatch.setattr(extensions.team, "run", run_team)
    monkeypatch.setattr(extensions, "install", install)
    explicit_lists = [] if caller_has_fixed_lists else None

    result = await extensions.create(
        "Use letter counts",
        "tool",
        "consumer",
        "root",
        "",
        1,
        dependencies=explicit_lists,
        permissions=explicit_lists,
        input_from="letter_counts",
    )

    manifest = result["manifest"]
    assert manifest["permissions"] == ([] if caller_has_fixed_lists else ["network"])
    assert manifest["dependencies"] == ([] if caller_has_fixed_lists else ["httpx==0.28.1"])
    assert manifest["example"] == {"char_frequency": {"а": 3, "б": 2, "в": 1}}
    assert accepted["smoke_result"]["passed"] is True
    assert result["pipeline"] == {
        "producer": "letter_counts",
        "consumer": "consumer",
        "input_field": "char_frequency",
        "delivery_tool": "send_file",
    }
    smoke.assert_awaited_once()


@pytest.mark.parametrize("kind", ["agent", "subagent"])
async def test_agent_factory_constraints_survive_web_research_and_qa(kind):
    import json

    from t_bot.team_stages import RoleStages

    contexts = {}

    async def ask(role, context, schema, phase, **kwargs):
        contexts[phase] = context
        if phase == "analyst_plan":
            return {"queries": ["Google ADK delegation"]}
        if phase == "qa_write":
            return {"tests": "import extension"}
        return {
            "objective": "Proofread text",
            "requirements": ["Delegate to editor"],
            "acceptance_criteria": ["Correct spelling"],
        }

    research = AsyncMock(return_value=([], [{"text": "Use Azure create_prompt_agent"}]))
    stages = RoleStages("Proofread text", ask, kind=kind)
    spec = await stages.prepare_initial_specification("Build factory", research)
    await stages.write_qa_suite(spec, {}, {}, "")
    for phase in ("analyst_plan", "analyst_revision", "pm_final", "qa_write"):
        data = json.loads(contexts[phase].split("\n", 1)[-1])
        contract = data["host_contract"]
        assert "Google ADK" in contract and "LiteLlm with Ollama" in contract
        assert "build_agent(model, api_base)" in contract
        assert "Azure" not in contract


@pytest.mark.parametrize("kind", ["agent", "subagent", "tool"])
@pytest.mark.parametrize("fixed", [True, False])
def test_generated_factories_reuse_host_adk_without_dropping_explicit_pins(kind, fixed):
    from t_bot.extension_generation import GenerationContract

    pins = ["Google_ADK==1.0.0", "litellm==1.0.0", "six==1.17.0"]
    base = Manifest(
        id="writer",
        kind=kind,
        version=1,
        description="Writer",
        example_usage="Proofread",
        dependencies=pins if fixed else [],
    )
    contract = GenerationContract.prepare(
        base, None, fixed_permissions=False, fixed_dependencies=fixed
    )
    candidate = contract.validate_manifest({**base.model_dump(), "dependencies": pins})
    assert candidate.dependencies == (pins if fixed or kind == "tool" else ["six==1.17.0"])
