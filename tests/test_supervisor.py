import asyncio
import sys
from contextlib import closing

from t_bot.cli import backup
from t_bot.store import Store
from t_bot.supervisor import supervise


async def test_supervisor_restarts_a_real_child_process(settings, monkeypatch, tmp_path):
    counter = tmp_path / "starts.txt"
    script = tmp_path / "worker.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        f"p = Path({str(counter)!r})\n"
        "count = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(count))\n"
        "sys.exit(75 if count == 1 else 0)\n"
    )
    launch = asyncio.create_subprocess_exec

    async def child_process(*args, **kwargs):
        return await launch(sys.executable, str(script), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", child_process)
    assert await asyncio.wait_for(supervise(settings), 8) == 0
    assert counter.read_text() == "2"


async def test_backup_contains_state_sessions_and_extensions(settings, store, components, tmp_path):
    runtime, extensions, _, _ = components
    report = {
        "id": "b" * 32,
        "user_id": 1,
        "extension_id": "example",
        "status": "failed",
        "stage": "PM",
        "error": "Offline",
    }
    await extensions.team.save(report)
    store.set("model:root", "other-model")
    await runtime.sessions.create_session(app_name="t_bot", user_id="1", session_id="saved")
    backup_path = tmp_path / "snapshot"
    backup(settings, backup_path)
    copied = Store(backup_path / "state.sqlite3")
    try:
        assert copied.get("model:root") == "other-model"
        assert (backup_path / "sessions.sqlite3").is_file()
        assert (backup_path / "extensions").is_dir()
        assert (backup_path / "team_runs" / report["id"] / "report.json").is_file()
    finally:
        copied.close()


async def test_stop_child_kills_and_reaps_after_grace_period():
    from t_bot.supervisor import stop_child

    script = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(60)"
    )
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE
    )
    waiter = asyncio.create_task(child.wait())
    try:
        async with asyncio.timeout(5):
            assert await child.stdout.readline() == b"ready\n"
            await stop_child(child, waiter, grace_seconds=0.01)
        assert child.returncode == -9
        assert not waiter.cancelled()
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


def test_stop_never_signals_when_a_locked_pid_record_is_invalid(settings, monkeypatch):
    import pytest

    from t_bot.errors import BotError
    from t_bot.supervisor import process_lock, stop_supervisor

    path = settings.data_dir / "supervisor.lock"
    sent = []
    monkeypatch.setattr("t_bot.supervisor.os.kill", lambda *args: sent.append(args))
    with process_lock(path):
        path.write_text("0")
        with pytest.raises(BotError, match="PID"):
            stop_supervisor(settings)
    assert sent == []


def test_backup_is_rejected_inside_the_bot_workspace(settings):
    import pytest

    from t_bot.errors import BotError

    destination = settings.filesystem_root / "backup"
    with pytest.raises(BotError, match="FILESYSTEM_ROOT"):
        backup(settings, destination)
    assert not destination.exists()


def test_failed_backup_never_publishes_incomplete_destination(
    settings, store, tmp_path, monkeypatch
):
    import pytest

    from t_bot.errors import BotError

    def fail_copy(*args, **kwargs):
        raise OSError("disk full")

    destination = tmp_path / "snapshot"
    monkeypatch.setattr("t_bot.cli.shutil.copytree", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        backup(settings, destination)
    assert not destination.exists()
    assert list(tmp_path.glob(".t-bot-backup-*")) == []

    destination.mkdir()
    existing = destination / "existing.txt"
    existing.write_text("keep")
    with pytest.raises(BotError, match="вже існує"):
        backup(settings, destination)
    assert existing.read_text() == "keep"


def test_backup_before_first_run_does_not_create_live_database(settings, tmp_path):
    source = settings.data_dir / "state.sqlite3"
    destination = tmp_path / "snapshot"
    assert not source.exists()
    backup(settings, destination)
    assert not source.exists()
    with closing(Store(destination / "state.sqlite3")) as saved:
        assert saved.get("worker_state") is None


def test_backup_refuses_while_supervisor_holds_its_lock(settings, tmp_path):
    import pytest

    from t_bot.errors import BotError
    from t_bot.supervisor import process_lock

    destination = tmp_path / "snapshot"
    with (
        process_lock(settings.data_dir / "supervisor.lock"),
        pytest.raises(BotError, match="Інший екземпляр"),
    ):
        backup(settings, destination)
    assert not destination.exists()


async def test_signal_registration_restores_previous_handler_when_work_exits():
    import signal

    import pytest

    from t_bot.supervisor import termination_signals

    def previous(signum, frame):
        return None

    saved = signal.signal(signal.SIGTERM, previous)
    try:
        with (
            pytest.raises(ValueError, match="startup failed"),
            termination_signals(asyncio.Event()),
        ):
            raise ValueError("startup failed")
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        signal.signal(signal.SIGTERM, saved)


async def test_restart_limit_notifies_once_and_clears_pending_restart(settings, store, monkeypatch):
    class EarlyFailure:
        returncode = 1

        async def wait(self):
            return self.returncode

    async def launch(*args, **kwargs):
        return EarlyFailure()

    class ExpireNow:
        async def __aenter__(self):
            raise TimeoutError

        async def __aexit__(self, *exc):
            return None

    store.set("restart_pending", {"chat_id": 5})
    monkeypatch.setattr("t_bot.supervisor.asyncio.create_subprocess_exec", launch)
    monkeypatch.setattr("t_bot.supervisor.asyncio.timeout", lambda seconds: ExpireNow())
    assert await supervise(settings) == 1
    assert store.get("restart_pending") is None
    assert store.get("worker_state")["reason"] == "restart_limit"
    assert len(store.pending_messages()) == 1
    assert "Перезапуск не вдався" in store.pending_messages()[0]["text"]
