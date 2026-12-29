import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from t_bot.development_progress import ProgressReporter
from t_bot.team_artifacts import ArtifactError, ArtifactStore
from t_bot.team_role_runs import RoleRunner, RunJournal


def bundle(root: Path, reference: dict) -> Path:
    return root / "artifacts" / f"{reference['kind']}--{reference['id']}"


async def test_versioned_physical_artifacts_round_trip_exact_bytes(tmp_path):
    store = ArtifactStore(tmp_path)
    original = {
        "source": "def invoke(payload):\r\n    return {'у': payload}\r\n",
        "manifest": {"id": "example", "version": 1},
        "tests": "assert True\n",
        "tool_contract": {"input_schema": {"type": "object"}},
        "notes": "Результат",
    }
    first = await store.publish("developer", original)
    second = await store.publish("developer", {**original, "source": "pass\n"})
    first_dir = bundle(tmp_path, first)
    assert first != second
    assert (first_dir / "extension.py").read_bytes() == original["source"].encode()
    assert (first_dir / "tests.py").read_bytes() == original["tests"].encode()
    assert json.loads((first_dir / "manifest.json").read_text()) == original["manifest"]
    assert json.loads((first_dir / "tool-contract.json").read_text()) == original["tool_contract"]
    assert json.loads((first_dir / "artifact.json").read_text()) == first
    assert await store.load(first) == original
    assert (await store.load(second))["source"] == "pass\n"


@pytest.mark.parametrize("alteration", ["contents", "symlink", "missing"])
async def test_corrupted_handoff_is_never_consumed(tmp_path, alteration):
    store = ArtifactStore(tmp_path)
    reference = await store.publish("candidate", {"source": "pass\n"})
    path = bundle(tmp_path, reference) / "extension.py"
    if alteration == "contents":
        path.write_text("unexpected")
    else:
        path.unlink()
        if alteration == "symlink":
            outside = tmp_path / "outside.py"
            outside.write_text("pass\n")
            path.symlink_to(outside)
    with pytest.raises(ArtifactError):
        await store.load(reference)


async def test_artifacts_are_isolated_per_build_and_host_names_only(tmp_path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first, second = ArtifactStore(first_root), ArtifactStore(second_root)
    reference = await first.publish("role", {"source": "pass", "filename": "../outside"})
    assert not (tmp_path / "outside").exists()
    with pytest.raises(ArtifactError):
        await second.load(reference)
    with pytest.raises(ArtifactError):
        await first.publish("../outside", {"source": "pass"})


async def test_journal_reads_file_not_mutated_in_memory_and_binds_qa_version(tmp_path):
    report = {"id": "build", "calls": 0, "events": []}
    journal = RunJournal(report, ProgressReporter(), AsyncMock(), ArtifactStore(tmp_path))
    candidate = await journal.publish(
        "validated-candidate", {"source": "pass"}, handoff="candidate"
    )
    candidate["source"] = "different"
    assert (await journal.handoff("candidate", candidate))["source"] == "pass"
    await journal.publish("specification", {"objective": "Task"}, handoff="specification")
    await journal.publish("qa-suite", {"tests": "assert True"}, handoff="tests")
    await journal.publish(
        "qa-execution",
        {"passed": True},
        handoff="execution",
        inputs=("specification", "candidate", "tests"),
    )
    await journal.require_tested_handoff({"passed": True})
    await journal.publish("validated-candidate", {"source": "new"}, handoff="candidate")
    with pytest.raises(ArtifactError, match="QA"):
        await journal.require_tested_handoff({"passed": True})


async def test_each_role_has_independent_inputs_and_accepted_output(tmp_path, settings):
    report = {"id": "build", "calls": 0, "events": []}
    journal = RunJournal(report, ProgressReporter(), AsyncMock(), ArtifactStore(tmp_path))
    await journal.publish("request", {"request": "A task"}, handoff="request")
    roles = AsyncMock()
    roles.ask.return_value = {"objective": "Draft"}
    runner = RoleRunner(roles, settings, "fake", journal)

    async def normalize(response):
        response["verified"] = True

    accepted = await runner.ask(
        "PM", "User context", {"type": "object"}, "pm_draft", check=normalize
    )
    assert accepted == {"objective": "Draft", "verified": True}
    input_ref = report["artifact_heads"]["role-input:pm_draft"]
    output_ref = report["artifact_heads"]["role:pm_draft"]
    proposal_ref = report["artifact_heads"]["role-proposal:pm_draft"]
    input_dir = bundle(tmp_path, input_ref)
    assert (input_dir / "context.txt").read_text() == "User context"
    assert "project manager" in (input_dir / "instruction.txt").read_text()
    assert json.loads((input_dir / "schema.json").read_text()) == {"type": "object"}
    assert proposal_ref["inputs"] == {"role-input:pm_draft": input_ref["id"]}
    assert output_ref["inputs"] == {"role-proposal:pm_draft": proposal_ref["id"]}
    assert not (await journal.handoff("role-proposal:pm_draft", {})).get("verified")
    assert await journal.handoff("role:pm_draft", {}) == accepted
    roles.ask.assert_awaited_once_with("PM", "fake", "User context", {"type": "object"})


async def test_artifact_io_failure_does_not_retry_model(tmp_path, settings, monkeypatch):
    store = ArtifactStore(tmp_path)
    roles = AsyncMock()
    roles.ask.return_value = {"objective": "Draft"}
    journal = RunJournal(
        {"id": "build", "calls": 0, "events": []}, ProgressReporter(), AsyncMock(), store
    )
    original = store.publish

    async def fail_output(kind, payload, **kwargs):
        if kind.endswith("-output"):
            raise ArtifactError("disk unavailable")
        return await original(kind, payload, **kwargs)

    monkeypatch.setattr(store, "publish", fail_output)
    with pytest.raises(ArtifactError, match="disk"):
        await RoleRunner(roles, settings, "fake", journal).ask(
            "PM", "Context", {"type": "object"}, "pm_draft"
        )
    assert roles.ask.await_count == 1
