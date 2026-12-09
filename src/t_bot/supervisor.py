import asyncio
import fcntl
import os
import signal
import sys
import time
from collections import deque
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from t_bot.config import Settings
from t_bot.errors import BotError

RESTART_EXIT_CODE = 75


@contextmanager
def process_lock(path: Path) -> Iterator[None]:
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BotError("Інший екземпляр уже працює.") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def termination_signals(stop: asyncio.Event) -> Iterator[None]:
    """Own CLI signal registrations for one run, including interrupted startup."""
    loop = asyncio.get_running_loop()
    registered = []
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.getsignal(sig)
            loop.add_signal_handler(sig, stop.set)
            registered.append((sig, previous))
        yield
    finally:
        for sig, previous in reversed(registered):
            loop.remove_signal_handler(sig)
            if previous is not None:
                signal.signal(sig, previous)


async def supervise(settings: Settings) -> int:
    stop = asyncio.Event()
    failures: deque[float] = deque()
    with process_lock(settings.data_dir / "supervisor.lock"), termination_signals(stop):
        while not stop.is_set():
            environment = os.environ.copy()
            environment["T_BOT_SUPERVISED"] = "1"
            child = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "t_bot",
                "worker",
                env=environment,
            )
            started = time.monotonic()
            wait_child = asyncio.create_task(child.wait())
            wait_stop = asyncio.create_task(stop.wait())
            try:
                await asyncio.wait([wait_child, wait_stop], return_when=asyncio.FIRST_COMPLETED)
                if stop.is_set() and child.returncode is None:
                    await stop_child(child, wait_child, settings.shutdown_timeout_seconds + 20)
                    return 0
                code = await asyncio.shield(wait_child)
                if code == 0:
                    return 0
                now = time.monotonic()
                if now - started < settings.restart_cooldown_seconds:
                    failures.append(now)
                while failures and now - failures[0] > 300:
                    failures.popleft()
                if len(failures) >= 5:
                    from t_bot.store import Store

                    with (
                        closing(Store(settings.data_dir / "state.sqlite3")) as store,
                        store.transaction(),
                    ):
                        pending = store.get("restart_pending")
                        if pending:
                            store.notify(
                                pending["chat_id"], "Перезапуск не вдався: перевірте журнали."
                            )
                            store.set("restart_pending", None)
                        store.set("worker_state", {"ready": False, "reason": "restart_limit"})
                    return 1
                # Backoff also bounds repeated requested restarts after early startup failures.
                try:
                    async with asyncio.timeout(min(2 ** len(failures), 30)):
                        await stop.wait()
                except TimeoutError:
                    continue
            finally:
                if child.returncode is None:
                    await stop_child(child, wait_child, settings.shutdown_timeout_seconds + 20)
                wait_stop.cancel()
                await asyncio.gather(wait_stop, return_exceptions=True)

    return 0


async def stop_child(
    child: asyncio.subprocess.Process, wait_child: asyncio.Task[int], grace_seconds: float
) -> None:
    # asyncio.wait leaves the reaper alive when the grace period expires.
    try:
        child.terminate()
    except ProcessLookupError:
        pass  # The worker exited after we checked its return code.
    done, _ = await asyncio.wait({wait_child}, timeout=grace_seconds)
    if not done:
        try:
            child.kill()
        except ProcessLookupError:
            pass
    await wait_child


def stop_supervisor(settings: Settings) -> None:
    path = settings.data_dir / "supervisor.lock"
    if not path.exists():
        raise BotError("Supervisor не запущено.")
    with path.open("r+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                pid = int(handle.read())
            except ValueError as exc:
                raise BotError("Supervisor ще не записав PID; повторіть команду.") from exc
            if pid <= 1:
                raise BotError("Некоректний PID supervisor; сигнал не надіслано.") from None
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError as exc:
                raise BotError("Supervisor уже завершився.") from exc
            return
        raise BotError("Supervisor не запущено.")
