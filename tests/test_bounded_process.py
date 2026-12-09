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
