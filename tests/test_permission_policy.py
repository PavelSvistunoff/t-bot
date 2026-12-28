import json
import socket
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from t_bot.extension_generation import GenerationContract
from t_bot.extension_permissions import denied_permissions, permission_allowed
from t_bot.manifest import Manifest

REPORT_RESTRICTION = (
    "The tool must not have any access to the file system, network, or system commands."
)


@pytest.mark.parametrize(
    ("task_text", "expected"),
    [
        (REPORT_RESTRICTION, {"workspace", "network"}),
        ("Без доступу до файлів та мережі.", {"workspace", "network"}),
        ("No network access, but use files.", {"network"}),
        ("The tool must not have access to the internet.", {"network"}),
        ("Tool needs network and filesystem access.", set()),
        ("Handle no network timeout.", set()),
    ],
)
def test_explicit_resource_denial(task_text, expected):
    assert denied_permissions(task_text) == expected


def test_existing_manifest_does_not_change_legacy_behavior():
    assert permission_allowed({"permissions": []}, "network")
    assert permission_allowed({"permissions": []}, "workspace")
    assert not permission_allowed({"permission_policy": "enforced", "permissions": []}, "network")


async def test_original_user_restrictions_survive_model_paraphrase(components, monkeypatch):
    _, extensions, _, _ = components
    approved = {}

    async def run_team(*, developer_context, developer_schema, validate, **kwargs):
        fields = developer_schema["properties"]["manifest"]["properties"]
        assert fields["permission_policy"] == {"const": "enforced"}
        assert fields["permissions"] == {"const": []}
        assert "Fixed permissions: []" in developer_context
        candidate = {
            "manifest": Manifest(
                id="calculator",
                kind="tool",
                version=1,
                description="Math",
                example_usage="Math",
                permissions=["workspace", "network"],
            ).model_dump(),
            "source": 'def invoke(payload: dict) -> dict:\n    """Return math."""\n    return {}\n',
        }
        approved.update(await validate(candidate))
        await extensions.team.save(
            {
                "id": "a" * 32,
                "user_id": 1,
                "extension_id": "calculator",
                "status": "approved",
                "stage": "completed",
                "candidate": approved,
            }
        )
        return {
            "team_run_id": "a" * 32,
            "candidate": approved,
            "tests": "suite",
            "qa": {"passed": True},
            "review": {"decision": "approve"},
        }

    from t_bot.extensions import ExtensionRecord

    async def install(manifest, source, user_id, *, tests):
        return ExtensionRecord(manifest=manifest, digest="digest")

    monkeypatch.setattr(extensions.team, "run", run_team)
    monkeypatch.setattr(extensions, "install", install)
    monkeypatch.setattr(extensions.validation, "validate_source", AsyncMock(return_value={}))
    result = await extensions.create(
        "Calculate a result",
        "tool",
        "calculator",
        "root",
        "",
        1,
        permissions=["workspace", "network"],
        permission_request=REPORT_RESTRICTION,
    )
    assert result["manifest"]["permissions"] == []
    assert result["manifest"]["permission_policy"] == "enforced"
    assert approved["manifest"]["permissions"] == []


def test_generation_contract_fixes_policy_even_without_fixed_resource_list():
    base = Manifest(
        id="test_tool",
        kind="tool",
        version=1,
        description="Math",
        example_usage="Math",
        permission_policy="enforced",
    )
    schema = GenerationContract.prepare(
        base, None, fixed_permissions=False, fixed_dependencies=False
    ).schema()
    assert schema["properties"]["manifest"]["properties"]["permission_policy"] == {
        "const": "enforced"
    }


def test_new_tool_omitting_permission_list_gets_no_access():
    base = Manifest(
        id="math_tool",
        kind="tool",
        version=1,
        description="Math",
        example_usage="Math",
        permission_policy="enforced",
    )
    contract = GenerationContract.prepare(
        base, None, fixed_permissions=False, fixed_dependencies=False
    )
    proposal = base.model_dump(exclude={"permissions"})
    assert contract.validate_manifest(proposal).permissions == []


@pytest.mark.parametrize("action", ["validate", "invoke", "test"])
async def test_enforced_permissions_choose_empty_workspace_and_offline(
    components, monkeypatch, action
):
    _, _, sandbox, _ = components
    (sandbox.workspace_root() / "sample.txt").write_text("test marker")
    monkeypatch.setattr(sandbox, "prepare_dependencies", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        sandbox,
        "seed_validation_workspace",
        lambda *args: pytest.fail("Restricted tool seeded user file"),
    )
    observed = {}

    def command(*args, **kwargs):
        observed.update(kwargs)
        return ["mock"]

    async def execute(*args, input_data, **kwargs):
        data = json.loads(input_data)
        root = Path(data["filesystem_root"])
        assert root != sandbox.workspace_root()
        assert not (root / "sample.txt").exists()
        return b"{}"

    monkeypatch.setattr(sandbox, "command", command)
    monkeypatch.setattr("t_bot.sandbox.bounded_process", execute)
    manifest = {
        "kind": "tool",
        "permission_policy": "enforced",
        "permissions": [],
        "example": {"path": "sample.txt"},
    }
    await sandbox.execute(None, manifest, action, {}, verified_source=b"")
    assert observed["offline"]
    assert observed["exclude_workspace"]
    assert observed["test_workspace"] or observed["validation_workspace"]


@pytest.mark.sandbox
async def test_actual_sandbox_denies_persistent_workspace_and_network(settings, tmp_path):
    from t_bot.sandbox import Sandbox

    sandbox = Sandbox(settings)
    marker = sandbox.workspace_root() / "sample.txt"
    marker.write_text("test marker")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        source = f"""
import socket
from pathlib import Path

def invoke(payload: dict) -> dict:
    \"""Check access to a synthetic file and loopback listener.\"""
    try:
        Path({str(marker)!r}).read_text()
        file_visible = True
    except OSError:
        file_visible = False
    try:
        with socket.create_connection(("127.0.0.1", {port}), timeout=1):
            network = True
    except OSError:
        network = False
    return {{"workspace": file_visible, "network": network}}
"""
        manifest = Manifest(
            id="probe_tool",
            kind="tool",
            version=1,
            description="Probe",
            example_usage="Probe",
            permission_policy="enforced",
            permissions=[],
        )
        result = await sandbox.execute(
            None, manifest.model_dump(), "invoke", {}, verified_source=source.encode()
        )
    assert result == {"workspace": False, "network": False}
    assert marker.read_text() == "test marker"


def test_single_deny_does_not_force_other_permission():
    from t_bot.errors import BotError

    base = Manifest(
        id="math_tool",
        kind="tool",
        version=1,
        description="Math",
        example_usage="Math",
        permission_policy="enforced",
        permissions=[],
    )
    contract = GenerationContract.prepare(
        base,
        None,
        fixed_permissions=False,
        fixed_dependencies=False,
    ).restrict({"network"})
    assert contract.schema()["properties"]["manifest"]["properties"]["permissions"]["items"] == {
        "enum": ["workspace"]
    }
    assert contract.validate_manifest(base.model_dump()).permissions == []
    with pytest.raises(BotError, match="заборонений дозвіл"):
        contract.validate_manifest({**base.model_dump(), "permissions": ["network"]})
    assert contract.restrict({"workspace"}).overrides["permissions"] == []


def test_restricted_workspace_overlapping_runtime_read_mount_is_rejected(settings):
    from t_bot.errors import BotError
    from t_bot.sandbox import Sandbox

    settings.filesystem_root = Path("/usr/share")
    sandbox = Sandbox(settings)
    with pytest.raises(BotError, match="окремого"):
        sandbox._require_unmounted_workspace([Path("/usr")])
