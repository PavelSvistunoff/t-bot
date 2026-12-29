import hashlib
import sqlite3
from unittest.mock import AsyncMock, call

import pytest
from telegram.error import NetworkError

from t_bot.build_reports import BuildReports
from t_bot.errors import BotError
from t_bot.runtime import Invocation, current_invocation
from t_bot.telegram_outbox import TelegramOutbox


async def test_retry_rolls_back_nested_writes_before_replaying(store):
    attempts = []

    def change(db):
        attempts.append(store.get("counter", 0))
        store.set("counter", attempts[-1] + 1)
        if len(attempts) == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return db.in_transaction

    assert await store.write_transaction(change)
    assert attempts == [0, 0]
    assert store.get("counter") == 1
    assert not store.connection.in_transaction


async def test_registered_admin_tool_checks_each_invocation(components):
    runtime, _, _, control = components
    tools = {tool.__name__: tool for tool in runtime.admin.functions}
    token = current_invocation.set(Invocation(1, 5, 1))
    try:
        assert not (await tools["list_resources"]("jobs"))["restart_pending"]
        current_invocation.set(Invocation(99, 5, 2))
        with pytest.raises(BotError, match="Доступ заборонено"):
            await tools["restart_bot"]("test")
        assert not control.requested
    finally:
        current_invocation.reset(token)


async def test_new_sender_resumes_only_the_missing_chunk(store, monkeypatch):
    now = 10.0
    monkeypatch.setattr("t_bot.telegram_outbox.time", lambda: now)
    first = "😀" * 1750
    store.notify(1, first + "end")
    store.notify(2, "other")
    send = AsyncMock(side_effect=[None, NetworkError("offline"), None])
    await TelegramOutbox(store, send).flush()
    assert send.await_args_list == [
        call(chat_id=1, text=first),
        call(chat_id=1, text="end"),
        call(chat_id=2, text="other"),
    ]
    retry = AsyncMock()
    sender = TelegramOutbox(store, retry)
    await sender.flush()
    retry.assert_not_awaited()
    now += 1
    await sender.flush()
    retry.assert_awaited_once_with(chat_id=1, text="end")
    assert store.pending_messages() == []


@pytest.mark.parametrize(
    ("source", "expected"), [("original", "active"), ("changed", "interrupted")]
)
async def test_report_recovery_checks_source_and_owner(settings, source, expected):
    settings.allowed_user_ids = {1, 2}
    build_id = "a" * 32
    await BuildReports(settings).save(
        {
            "id": build_id,
            "user_id": 1,
            "extension_id": "sample",
            "status": "approved",
            "stage": "activation",
            "candidate": {"manifest": {"id": "sample", "version": 1}, "source": source},
        }
    )
    history = BuildReports(settings)
    await history.recover({("sample", build_id): hashlib.sha256(b"original").hexdigest()})
    assert history.report(build_id, 1)["status"] == expected
    assert history.reports(2) == []
    with pytest.raises(BotError, match="Доступ"):
        history.report(build_id, 2)
