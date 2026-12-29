import json
from unittest.mock import AsyncMock

import pytest

from t_bot.development_progress import ProgressReporter
from t_bot.team_artifacts import ArtifactError, ArtifactStore
from t_bot.team_role_runs import RoleRunner, RunJournal


async def test_shared_files_round_trip_and_replace_stale_handoffs(tmp_path):
    store = ArtifactStore(tmp_path)
    original = {
        "source": "def invoke(payload):\r\n    return {'у': payload}\r\n",
        "manifest": {"id": "example", "version": 1},
        "tests": "assert True\n",
        "tool_contract": {"input_schema": {"type": "object"}},
        "notes": "Результат",
    }
    first = await store.publish("developer", original)
    assert await store.load(first) == original
    assert (tmp_path / "extension.py").read_bytes() == original["source"].encode()
    assert (tmp_path / "tests.py").read_bytes() == original["tests"].encode()
    assert json.loads((tmp_path / "manifest.json").read_text()) == original["manifest"]
    assert (
        json.loads((tmp_path / "stage-developer.tool-contract.json").read_text())
        == original["tool_contract"]
    )
    second = await store.publish("developer", {**original, "source": "pass\n"})
    with pytest.raises(ArtifactError):
        await store.load(first)
    assert (await store.load(second))["source"] == "pass\n"
    assert (tmp_path / "extension.py").read_bytes() == b"pass\n"
    assert all(path.is_file() for path in tmp_path.iterdir())


@pytest.mark.parametrize("alteration", ["contents", "symlink", "missing"])
async def test_corrupted_handoff_is_never_consumed(tmp_path, alteration):
    store = ArtifactStore(tmp_path)
    reference = await store.publish("candidate", {"source": "pass\n"})
    path = tmp_path / "extension.py"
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
    assert (tmp_path / "stage-pm_draft-input.context.txt").read_text() == "User context"
    assert "project manager" in (tmp_path / "stage-pm_draft-input.instruction.txt").read_text()
    assert json.loads((tmp_path / "stage-pm_draft-input.schema.json").read_text()) == {
        "type": "object"
    }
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


async def test_next_build_reuses_shared_contents_and_retires_only_managed_files(tmp_path):
    first = ArtifactStore(tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("keep")
    data = {"objective": "compute"}
    await first.publish("pm_draft-output", data)
    await first.publish("specification", data)
    assert len(list(tmp_path.glob("stage-*.json"))) == 1

    second = ArtifactStore(tmp_path)
    current = await second.publish("pm_draft-output", data)
    assert await second.load(current) == data
    assert len(list(tmp_path.glob("stage-*.json"))) == 1
    assert notes.read_text() == "keep"


async def test_only_latest_draft_is_the_working_copy(tmp_path):
    store = ArtifactStore(tmp_path)
    accepted = await store.publish("validated-candidate", {"source": "old"})
    draft = await store.publish("developer-candidate", {"source": "new"})
    with pytest.raises(ArtifactError):
        await store.load(accepted)
    assert [file.name for file in tmp_path.glob("*.py")] == ["extension.py"]
    assert (tmp_path / "extension.py").read_text() == "new"
    assert (await store.load(draft))["source"] == "new"
    await store.publish("validated-candidate", {"source": "new"})
    assert (await store.load(draft))["source"] == "new"
    assert [file.name for file in tmp_path.glob("*.py")] == ["extension.py"]


async def test_restart_after_interrupted_publish_preserves_unrelated_files(tmp_path, monkeypatch):
    from t_bot import team_artifacts

    store = ArtifactStore(tmp_path)
    await store.publish("summary", {"step": 1})
    original = team_artifacts.write_file

    def interrupt(path, data):
        original(path, data)
        if path.name == "stage-summary.json":
            raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(team_artifacts, "write_file", interrupt)
        with pytest.raises(ArtifactError):
            await store.publish("summary", {"step": 2})

    notes = tmp_path / "stage-notes.json"
    notes.write_text("keep")
    recovered = ArtifactStore(tmp_path)
    current = await recovered.publish("summary", {"step": 3})
    assert await recovered.load(current) == {"step": 3}
    assert notes.read_text() == "keep"
    with pytest.raises(ArtifactError):
        await recovered.publish("notes", {"overwrite": True})
    assert notes.read_text() == "keep"


async def test_roles_use_same_current_files_and_reviewer_stays_independent(tmp_path, settings):
    store = ArtifactStore(tmp_path)
    journal = RunJournal(
        {"id": "build", "calls": 0, "events": []}, ProgressReporter(), AsyncMock(), store
    )
    roles = AsyncMock()
    runner = RoleRunner(roles, settings, "fake", journal)
    await journal.publish("installed", {"source": "old_source", "manifest": {"id": "echo"}})
    await journal.record_specification({"objective": "New objective"})
    await journal.publish("qa-suite", {"tests": "private_test"}, handoff="tests")
    roles.ask.return_value = {"ok": True}
    for role, phase in (
        ("PM", "pm_draft"),
        ("Analyst", "analyst_plan"),
        ("Developer", "developer"),
    ):
        await runner.ask(role, "{}", {}, phase)
        shared = json.loads(roles.ask.call_args.args[2])["working_copy"]
        assert shared["extension.py"] == "old_source"
        assert shared["manifest.json"] == {"id": "echo"}
        assert shared["specification.json"]["objective"] == "New objective"
    await journal.publish(
        "developer-candidate", {"source": "corrected_source", "manifest": {"id": "echo"}}
    )
    for role, phase in (
        ("QA", "qa_write"),
        ("Reviewer", "reviewer"),
        ("Supervisor", "supervisor"),
        ("Developer", "developer"),
    ):
        await runner.ask(role, "{}", {}, phase)
        context = roles.ask.call_args.args[2]
        assert "old_source" not in context
        assert json.loads(context)["working_copy"]["extension.py"] == "corrected_source"
        assert ("private_test" in context) == (role != "Reviewer")
    assert {path.name for path in tmp_path.glob("*.py")} == {"extension.py", "tests.py"}
    assert list(tmp_path.glob("*manifest.json")) == [tmp_path / "manifest.json"]


async def test_changes_during_role_call_invalidate_the_response(tmp_path, settings):
    journal = RunJournal(
        {"id": "build", "calls": 0, "events": []},
        ProgressReporter(),
        AsyncMock(),
        ArtifactStore(tmp_path),
    )
    await journal.publish("installed", {"source": "original"})
    roles = AsyncMock()

    async def change_file(*args):
        (tmp_path / "extension.py").write_text("unexpected")
        return {"source": "stale edit"}

    roles.ask.side_effect = change_file
    with pytest.raises(ArtifactError):
        await RoleRunner(roles, settings, "fake", journal).ask("Developer", "{}", {}, "developer")
    assert roles.ask.await_count == 1
    assert (tmp_path / "extension.py").read_text() == "unexpected"
