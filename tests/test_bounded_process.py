import asyncio
import sys

import pytest

from t_bot.errors import BotError
from t_bot.sandbox import bounded_process


async def test_sandbox_subprocess_output_is_bounded_and_the_worker_is_reaped():
    command = [
        sys.executable,
        "-c",
        "import sys, time; sys.stdout.buffer.write(b'x' * 400000); "
        "sys.stdout.flush(); time.sleep(15)",
    ]
    async with asyncio.timeout(5):
        with pytest.raises(BotError, match="ліміт виводу"):
            await bounded_process(command, timeout_seconds=3)


async def test_sandbox_subprocess_preserves_stderr_on_early_exit():
    command = [sys.executable, "-c", "import sys; sys.exit('test diagnostic')"]
    with pytest.raises(BotError, match="test diagnostic"):
        await bounded_process(command, input_data=b"x" * 125000, timeout_seconds=3)


async def test_concurrent_processes_own_separate_groups_and_preserve_output(monkeypatch):
    from os import killpg

    cleaned_groups = []

    def record_cleanup(group_id, signum):
        cleaned_groups.append(group_id)
        killpg(group_id, signum)

    monkeypatch.setattr("t_bot.sandbox.os.killpg", record_cleanup)
    command = [
        sys.executable,
        "-c",
        "import os, sys; print(os.getpid(), os.getpgrp(), sys.stdin.read())",
    ]
    async with asyncio.timeout(5):
        results = await asyncio.gather(
            bounded_process(command, input_data=b"first", timeout_seconds=3),
            bounded_process(command, input_data=b"second", timeout_seconds=3),
        )

    groups = []
    for output, expected in zip(results, ("first", "second"), strict=True):
        process_id, group_id, value = output.decode().split()
        assert process_id == group_id
        assert value == expected
        groups.append(int(group_id))
    assert len(set(groups)) == 2
    assert sorted(cleaned_groups) == sorted(groups)


@pytest.mark.parametrize("extra_bytes", [0, 1], ids=["at-limit", "over-limit"])
async def test_output_reader_retains_only_the_allowed_bytes(extra_bytes):
    from t_bot.sandbox import MAX_OUTPUT_BYTES, _read_limited_output

    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * (MAX_OUTPUT_BYTES + extra_bytes))
    stream.feed_eof()
    exceeded = asyncio.Event()

    output = await _read_limited_output(stream, exceeded)

    assert output == b"x" * MAX_OUTPUT_BYTES
    assert exceeded.is_set() == bool(extra_bytes)
    assert stream.at_eof()


async def test_timeout_cleans_the_group_after_the_leader_exits(monkeypatch):
    import os
    import signal

    original_kill = os.killpg
    killed_groups = []

    def observe_kill(group_id, signum):
        original_kill(group_id, signum)
        killed_groups.append((group_id, signum))

    monkeypatch.setattr("t_bot.sandbox.os.killpg", observe_kill)
    command = [
        sys.executable,
        "-c",
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])",
    ]
    # A benign child inherits the output pipes even after the Python leader exits.
    async with asyncio.timeout(6):
        with pytest.raises(TimeoutError):
            await bounded_process(command, timeout_seconds=2)

    assert len(killed_groups) == 1
    assert killed_groups[0][1] == signal.SIGKILL


async def test_cancelling_process_wait_reaps_its_leader(monkeypatch):
    import signal

    spawn = asyncio.create_subprocess_exec
    started = asyncio.Event()
    command = [sys.executable, "-c", "import time; time.sleep(15)"]
    processes = []

    async def observe_spawn(*args, **kwargs):
        process = await spawn(*args, **kwargs)
        if list(args) == command:
            processes.append(process)
            started.set()
        return process

    monkeypatch.setattr("t_bot.sandbox.asyncio.create_subprocess_exec", observe_spawn)
    task = asyncio.create_task(bounded_process(command, timeout_seconds=15))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await task
        assert processes[0].returncode == -signal.SIGKILL
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_memory_monitor_reports_a_process_over_its_budget(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from t_bot.sandbox import _monitor_process_memory

    probe = SimpleNamespace(communicate=AsyncMock(return_value=(b"  2048\n", b"")))
    spawn = AsyncMock(return_value=probe)
    monkeypatch.setattr("t_bot.sandbox.asyncio.create_subprocess_exec", spawn)

    with pytest.raises(BotError, match="ліміт пам’яті"):
        await _monitor_process_memory(SimpleNamespace(pid=123, returncode=None), memory_mb=1)
    spawn.assert_awaited_once()
    probe.communicate.assert_awaited_once()


async def test_cancelled_memory_monitor_reaps_its_own_probe(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from t_bot.sandbox import _monitor_process_memory

    reading = asyncio.Event()
    attempts = 0

    async def communicate():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            reading.set()
            await asyncio.Future()
        return b"", b""

    probe = SimpleNamespace(communicate=communicate, kill=Mock())
    spawn = AsyncMock(return_value=probe)
    monkeypatch.setattr("t_bot.sandbox.asyncio.create_subprocess_exec", spawn)
    monitor = asyncio.create_task(
        _monitor_process_memory(SimpleNamespace(pid=123, returncode=None), memory_mb=1)
    )
    await asyncio.wait_for(reading.wait(), 2)
    monitor.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(monitor, 2)

    probe.kill.assert_called_once_with()
    assert attempts == 2


async def test_unknown_sandbox_action_is_rejected_before_preparing_execution(settings, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from t_bot import sandbox_worker
    from t_bot.sandbox import Sandbox

    sandbox = Sandbox(settings)
    prepare = AsyncMock()
    monkeypatch.setattr(sandbox, "prepare_dependencies", prepare)
    load = Mock()
    monkeypatch.setattr(sandbox_worker, "load_module", load)

    with pytest.raises(BotError, match="Невідома дія"):
        await sandbox.execute(None, {}, "wrong_action", {})
    with pytest.raises(ValueError, match="Unknown sandbox action"):
        await sandbox_worker.run({"action": "wrong_action", "manifest": {}, "directory": "."})

    prepare.assert_not_awaited()
    load.assert_not_called()
