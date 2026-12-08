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
