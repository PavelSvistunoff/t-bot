import asyncio

from t_bot.application import run_worker
from t_bot.ollama import Ollama
from t_bot.store import Store
from t_bot.supervisor import RESTART_EXIT_CODE
from t_bot.telegram import TelegramAdapter


async def test_worker_restart_recovers_pending_notification(settings, monkeypatch):
    monkeypatch.setenv("T_BOT_SUPERVISED", "1")
    starts = 0
    active_stop = None
    notify = Store.notify

    def record_notification(store, chat_id, text):
        notify(store, chat_id, text)
        if active_stop and "Перезапуск завершено" in text:
            active_stop.set()

    async def start(adapter):
        nonlocal starts, active_stop
        starts += 1
        active_stop = adapter.restart.stop
        if starts == 1:
            adapter.restart.request(1, 5, "integration")

    async def flush(adapter):
        return None

    async def require_model(client, model):
        return None

    monkeypatch.setattr(Store, "notify", record_notification)
    monkeypatch.setattr(TelegramAdapter, "start", start)
    monkeypatch.setattr(TelegramAdapter, "flush", flush)
    monkeypatch.setattr(Ollama, "require_model", require_model)
    assert await run_worker(settings) == RESTART_EXIT_CODE
    store = Store(settings.data_dir / "state.sqlite3")
    assert store.get("restart_pending")["chat_id"] == 5
    store.set("model:root", "persisted-model")
    store.close()
    assert await run_worker(settings) == 0
    store = Store(settings.data_dir / "state.sqlite3")
    try:
        assert store.get("restart_pending") is None
        assert store.get("model:root") == "persisted-model"
        assert any("Перезапуск завершено" in row["text"] for row in store.pending_messages())
    finally:
        store.close()


async def test_worker_releases_resources_after_polling_cleanup_fails(settings, monkeypatch):
    import pytest

    from t_bot.runtime import AgentRuntime

    closed = []

    async def start(adapter):
        raise RuntimeError("startup failed")

    async def stop_polling(adapter):
        raise RuntimeError("polling cleanup failed")

    async def close(adapter):
        closed.append("telegram")

    close_ollama = Ollama.close
    close_runtime = AgentRuntime.close

    async def runtime_close(runtime):
        await close_runtime(runtime)
        closed.append("runtime")

    async def ollama_close(ollama):
        await close_ollama(ollama)
        closed.append("ollama")

    monkeypatch.setattr(TelegramAdapter, "start", start)
    monkeypatch.setattr(TelegramAdapter, "stop_polling", stop_polling)
    monkeypatch.setattr(TelegramAdapter, "close", close)
    monkeypatch.setattr(AgentRuntime, "close", runtime_close)
    monkeypatch.setattr(Ollama, "close", ollama_close)
    with pytest.raises(RuntimeError, match="polling cleanup failed"):
        await run_worker(settings)
    assert closed == ["telegram", "runtime", "ollama"]
    store = Store(settings.data_dir / "state.sqlite3")
    try:
        assert store.get("worker_state")["ready"] is False
    finally:
        store.close()


async def test_worker_stop_interrupts_model_readiness(settings, monkeypatch):
    started = asyncio.Event()
    finished = asyncio.Event()
    stop = asyncio.Event()

    async def start(adapter):
        nonlocal stop
        stop = adapter.restart.stop
        assert adapter.store.get("worker_state")["ready"] is False

    async def require_model(client, model):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    async def flush(adapter):
        return None

    monkeypatch.setattr(TelegramAdapter, "start", start)
    monkeypatch.setattr(TelegramAdapter, "flush", flush)
    monkeypatch.setattr(Ollama, "require_model", require_model)
    worker = asyncio.create_task(run_worker(settings))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            stop.set()
            assert await worker == 0
    finally:
        if not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
    assert finished.is_set()
