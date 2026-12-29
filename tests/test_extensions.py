import sqlite3

import pytest
from pydantic import ValidationError

from t_bot.errors import BotError
from t_bot.extensions import AGENT_TEMPLATE
from t_bot.manifest import Manifest

pytestmark = pytest.mark.sandbox
SOURCE = '''def invoke(payload: dict) -> dict:
    """Count words in text."""
    return {"count": len(payload["text"].split())}
'''


def manifest(**kwargs):
    return Manifest(
        id="word_count",
        kind="tool",
        description="Count words",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        example={"text": "two words"},
        example_usage="Count words in hello world",
        **kwargs,
    )


async def test_install_invoke_failed_update_and_replacement(components):
    runtime, extensions, _, _ = components
    record = await extensions.install(manifest(), SOURCE, 1)
    assert await extensions.invoke(record, {"text": "one two three"}, 1) == {"count": 3}
    with pytest.raises(BotError):
        await extensions.install(manifest(), "def broken(:", 1)
    assert (extensions.directory(manifest()) / "extension.py").read_text() == SOURCE
    await extensions.install(manifest(), SOURCE.replace('"count":', '"words":'), 1)
    assert len(extensions.records(active_only=False)) == 1
    assert extensions.directory(manifest()) == extensions.settings.extensions_dir / "word_count"
    assert "words" in (extensions.directory(manifest()) / "extension.py").read_text()
    with pytest.raises(BotError):
        await extensions.manage("word_count", "rollback", 1)
    assert "word_count" in [
        tool.name for tool in runtime.build_agent().tools if hasattr(tool, "name")
    ]
    await extensions.manage("word_count", "disable", 1)
    assert extensions.records() == []
    await extensions.manage("word_count", "enable", 1)
    await extensions.manage("word_count", "delete", 1)
    assert extensions.records(active_only=False) == []


async def test_adk_agent_factory_and_graph(components, monkeypatch):
    runtime, extensions, _, _ = components

    async def available(model):
        return None

    monkeypatch.setattr(extensions.ollama, "require_model", available)
    parent = Manifest(
        id="writer",
        kind="agent",
        entrypoint="build_agent",
        description="Writer",
        example_usage="Write text",
    )
    await extensions.install(parent, AGENT_TEMPLATE.replace("EXTENSION_ID", "writer"), 1)
    child = parent.model_copy(update={"id": "editor", "kind": "subagent", "parent": "writer"})
    await extensions.install(child, AGENT_TEMPLATE.replace("EXTENSION_ID", "editor"), 1)
    root = runtime.build_agent()
    writer = next(tool.agent for tool in root.tools if getattr(tool, "name", "") == "writer")
    assert any(getattr(tool, "name", "") == "editor" for tool in writer.tools)
    with pytest.raises(BotError):
        await extensions.manage("writer", "disable", 1)
    cyclic = parent.model_copy(update={"kind": "subagent", "parent": "editor"})
    with pytest.raises(BotError):
        await extensions.install(cyclic, AGENT_TEMPLATE.replace("EXTENSION_ID", "writer"), 1)
    assert extensions.get("writer").manifest == parent


async def test_paths_permissions_and_tampering(components):
    _, extensions, _, _ = components
    with pytest.raises(ValidationError):
        manifest().model_validate({**manifest().model_dump(), "id": "../escape"})
    with pytest.raises(BotError):
        await extensions.install(manifest(), SOURCE, 99)
    record = await extensions.install(manifest(), SOURCE, 1)
    (extensions.directory(record.manifest) / "extension.py").write_text("# tampered")
    with pytest.raises(BotError, match="змінився"):
        await extensions.invoke(record, {"text": "x"}, 1)


async def test_unapproved_dependency_denied(components, settings):
    _, _, sandbox, _ = components
    settings.allowed_dependencies = {"six==1.17.0"}
    with pytest.raises(BotError, match="ALLOWED_DEPENDENCIES"):
        await sandbox.provision(["requests==2.34.2"])


async def test_output_contract_rejects_update_without_replacing_active(components):
    _, extensions, _, _ = components
    await extensions.install(manifest(), SOURCE, 1)
    next_manifest = manifest().model_copy(
        update={
            "output_schema": {"type": "object", "required": ["missing_field"]},
        }
    )
    with pytest.raises(BotError):
        await extensions.install(next_manifest, SOURCE, 1)
    assert (extensions.directory(manifest()) / "extension.py").read_text() == SOURCE


def test_remote_json_schema_references_are_forbidden():
    with pytest.raises(ValidationError):
        Manifest.model_validate(
            {
                **manifest().model_dump(),
                "input_schema": {"type": "object", "$ref": "http://localhost/private"},
            }
        )


async def test_validation_example_uses_a_disposable_workspace(components, settings):
    _, extensions, _, _ = components
    source = '''from pathlib import Path

def invoke(payload: dict) -> dict:
    """Write the sample from the ordinary tool invocation."""
    Path("sample.txt").write_text(payload["text"])
    return {"written": True}
'''
    record = await extensions.install(manifest(), source, 1)
    assert not (settings.filesystem_root / "sample.txt").exists()
    assert await extensions.invoke(record, {"text": "confirmed invocation"}, 1) == {"written": True}
    assert (settings.filesystem_root / "sample.txt").read_text() == "confirmed invocation"


def test_validation_copies_only_named_workspace_inputs(components, settings, tmp_path):
    _, _, sandbox, _ = components
    settings.filesystem_root.mkdir()
    (settings.filesystem_root / "input.txt").write_text("fixture")
    (settings.filesystem_root / "empty.txt").touch()
    (settings.filesystem_root / ".env").write_text("private")
    (settings.filesystem_root / "other.txt").write_text("not an input")
    temporary = tmp_path / "validation"
    temporary.mkdir()
    sandbox.seed_validation_workspace(
        temporary,
        {
            "file_path": "input.txt",
            "empty_file": "empty.txt",
            "private_path": ".env",
            "label": "other.txt",
        },
    )
    assert sorted(item.name for item in temporary.iterdir()) == ["empty.txt", "input.txt"]
    assert (temporary / "empty.txt").read_bytes() == b""
    (temporary / "input.txt").write_text("new")
    assert (settings.filesystem_root / "input.txt").read_text() == "fixture"


async def test_install_failed_audit_restores_files_and_registry(components, store, monkeypatch):
    _, extensions, _, _ = components
    previous = await extensions.install(manifest(), SOURCE, 1)

    def unavailable(*args):
        raise sqlite3.OperationalError("temporary store failure")

    with monkeypatch.context() as failure:
        failure.setattr(store, "audit", unavailable)
        with pytest.raises(sqlite3.OperationalError, match="temporary store failure"):
            await extensions.install(manifest(), SOURCE, 1)

    assert extensions.get("word_count") == previous
    assert (extensions.directory(manifest()) / "extension.py").read_text() == SOURCE
    replacement = await extensions.install(manifest(), SOURCE, 1)
    assert extensions.get("word_count") == replacement


async def test_failed_management_audit_keeps_previous_active(components, store, monkeypatch):
    _, extensions, _, _ = components
    previous = await extensions.install(manifest(), SOURCE, 1)

    def unavailable(*args):
        raise sqlite3.OperationalError("temporary store failure")

    monkeypatch.setattr(store, "audit", unavailable)
    with pytest.raises(sqlite3.OperationalError, match="temporary store failure"):
        await extensions.manage("word_count", "disable", 1)
    assert extensions.get("word_count") == previous


async def test_declared_schema_dialect_matches_install_and_invocation(components):
    _, extensions, _, _ = components
    contract = manifest().model_copy(
        update={
            "input_schema": {
                "$schema": "http://json-schema.org/draft-04/schema#",
                "type": "object",
                "properties": {
                    "value": {"type": "integer", "minimum": 0, "exclusiveMinimum": True}
                },
                "required": ["value"],
            },
            "example": {"value": 2},
        }
    )
    source = '''def invoke(payload: dict) -> dict:
    """Return the supported positive quantity."""
    return {"quantity": payload["value"]}
'''
    record = await extensions.install(contract, source, 1)
    assert await extensions.invoke(record, {"value": 5}, 1) == {"quantity": 5}
    with pytest.raises(BotError, match="Некоректні аргументи"):
        await extensions.invoke(record, {"value": 0}, 1)


@pytest.mark.parametrize("published", [False, True])
async def test_cancel_during_activation_tracks_actual_registry(components, monkeypatch, published):
    import asyncio

    from t_bot.development_progress import ProgressReporter

    _, extensions, _, _ = components
    candidate = manifest()
    build = {
        "team_run_id": "a" * 32,
        "candidate": {"manifest": candidate.model_dump(), "source": SOURCE},
        "tests": "",
    }
    await extensions.team.save(
        {
            "id": build["team_run_id"],
            "status": "approved",
            "stage": "activation",
            "extension_id": candidate.id,
            "user_id": 1,
        }
    )
    original = extensions.install

    async def interrupt(*args, **kwargs):
        if published:
            await original(*args, **kwargs)
        raise asyncio.CancelledError

    monkeypatch.setattr(extensions, "install", interrupt)
    with pytest.raises(asyncio.CancelledError):
        await extensions._activate_build(build, candidate, 1, ProgressReporter())
    report = extensions.team.report(build["team_run_id"], 1)
    assert report["status"] == ("active" if published else "cancelled")
    assert bool(extensions.records()) == published
