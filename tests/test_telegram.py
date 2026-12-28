import asyncio
import sqlite3
from contextlib import asynccontextmanager
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest, NetworkError, RetryAfter

from t_bot.errors import BotError
from t_bot.jobs import Jobs
from t_bot.store import Store
from t_bot.telegram import TelegramAdapter, chunks


def test_telegram_unicode_limits():
    text = "аб😀" * 4000
    parts = chunks(text)
    assert "".join(parts) == text
    assert all(len(part.encode("utf-16-le")) // 2 <= 3500 for part in parts)


async def test_commands_and_access(settings, store, components, monkeypatch):
    runtime, extensions, _, control = components
    jobs = Jobs(settings, store, runtime)
    adapter = TelegramAdapter(settings, store, runtime.ollama, extensions, jobs, control)

    async def models():
        return ["gemma4:12b", "other:latest"]

    async def require_model(model):
        if model not in await models():
            raise BotError("Missing model")

    monkeypatch.setattr(runtime.ollama, "models", models)
    monkeypatch.setattr(runtime.ollama, "require_model", require_model)
    assert "gemma4:12b" in await adapter.command("/models", 1, 5)
    await adapter.command("/model other:latest", 1, 5)
    assert store.get("model:root") == "other:latest"
    with pytest.raises(BotError):
        await adapter.command("/restart", 99, 5)
    with pytest.raises(BotError):
        await adapter.command("/model absent", 1, 5)
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=5),
        effective_message=SimpleNamespace(text="hello"),
        update_id=100,
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    await adapter.handle(update, context)
    await adapter.handle(update, context)
    assert jobs.queue.qsize() == 1


async def test_open_access_accepts_messages_and_reports_actual_errors(settings, store, components):
    settings.allowed_user_ids = set()
    runtime, extensions, _, control = components
    jobs = Jobs(settings, store, runtime)
    adapter = TelegramAdapter(settings, store, runtime.ollama, extensions, jobs, control)
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=99),
        effective_chat=SimpleNamespace(id=5),
        effective_message=SimpleNamespace(text="hello"),
        update_id=200,
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    await adapter.handle(update, context)
    assert store.job(200)["user_id"] == 99
    update.update_id = 201
    update.effective_message.text = "/cancel"
    await adapter.handle(update, context)
    assert store.pending_messages()[-1]["text"] == "/cancel TASK_ID"
    context.bot.send_message.assert_not_awaited()


@pytest.fixture
def outbox_adapter(settings, store, components):
    runtime, extensions, _, control = components
    jobs = Jobs(settings, store, runtime)
    adapter = TelegramAdapter(settings, store, runtime.ollama, extensions, jobs, control)
    adapter.application = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))
    return adapter


@pytest.mark.parametrize("user_id", [1, 99])
async def test_other_bot_command_is_ignored_before_authorization(outbox_adapter, store, user_id):
    context = SimpleNamespace(bot=SimpleNamespace(username="MyBot", send_message=AsyncMock()))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_chat=SimpleNamespace(id=-50),
        effective_message=SimpleNamespace(text="/status@OtherBot"),
        update_id=300,
    )
    await outbox_adapter.handle(update, context)
    assert store.pending_messages() == []
    assert store.claim_update(update.update_id)
    context.bot.send_message.assert_not_awaited()


async def test_own_addressed_command_and_duplicate_update(outbox_adapter, store):
    context = SimpleNamespace(bot=SimpleNamespace(username="MyBot"))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=-50),
        effective_message=SimpleNamespace(text="  /new@mYbOT"),
        update_id=301,
    )
    await outbox_adapter.handle(update, context)
    await outbox_adapter.handle(update, context)
    assert store.get("session_generation:1:-50") == 1
    assert len(store.pending_messages()) == 1
    assert outbox_adapter.jobs.queue.empty()


async def test_long_reply_resumes_after_reopening_store(outbox_adapter, store, monkeypatch):
    now = 100.0
    monkeypatch.setattr("t_bot.telegram_outbox.time", lambda: now)
    text = "а" * 3500 + "б" * 3500 + "✅"
    store.notify(5, text)
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [None, NetworkError("temporary")]
    await outbox_adapter.flush()
    assert store.pending_messages()[0]["next_part"] == 1

    reopened = Store(store.path)
    original_store = outbox_adapter.outbox.store
    outbox_adapter.outbox.store = reopened
    send.reset_mock(side_effect=True)
    now += 1.0  # Wait until the transport retry is eligible.
    try:
        await outbox_adapter.flush()
        assert [call.kwargs["text"] for call in send.await_args_list] == chunks(text)[1:]
        assert reopened.pending_messages() == []
    finally:
        outbox_adapter.outbox.store = original_store
        reopened.close()


async def test_rate_limit_honors_full_delay_and_preserves_chunk_cursor(
    outbox_adapter, store, monkeypatch
):
    now = 100.0

    def clock():
        return now

    monkeypatch.setattr("t_bot.telegram_outbox.monotonic", clock)
    store.notify(5, "а" * 3500 + "далі")
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [None, RetryAfter(45), None]
    await outbox_adapter.flush()
    assert store.pending_messages()[0]["next_part"] == 1
    now = 144.9
    await outbox_adapter.flush()
    assert send.await_count == 2
    now = 145.0
    await outbox_adapter.flush()
    assert [call.kwargs["text"] for call in send.await_args_list] == ["а" * 3500, "далі", "далі"]
    assert store.pending_messages() == []


async def test_definite_rejection_does_not_block_next_reply(outbox_adapter, store):
    store.notify(5, "не доставлено")
    store.notify(6, "наступна відповідь")
    ids = [message["id"] for message in store.pending_messages()]
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [BadRequest("chat not found"), None]
    await outbox_adapter.flush()
    assert [call.kwargs["chat_id"] for call in send.await_args_list] == [5, 6]
    assert store.pending_messages() == []
    rows = store.connection.execute(
        "SELECT id,sent,delivery_error FROM outbox ORDER BY id"
    ).fetchall()
    assert [tuple(row) for row in rows] == [(ids[0], 0, "BadRequest"), (ids[1], 1, None)]


async def test_edits_are_not_dispatched_as_new_requests(settings, store, components):
    from datetime import UTC, datetime

    from telegram import Chat, Message, Update, User

    runtime, extensions, _, control = components
    adapter = TelegramAdapter(
        settings, store, runtime.ollama, extensions, Jobs(settings, store, runtime), control
    )
    message = Message(
        message_id=5,
        date=datetime.now(UTC),
        chat=Chat(5, "private"),
        from_user=User(1, "User", False),
        text="/restart",
    )
    handler = adapter.application.handlers[0][0]
    assert handler.check_update(Update(100, message=message))
    assert not handler.check_update(Update(101, edited_message=message))


async def test_network_outage_backoff_grows_then_resets(outbox_adapter, store, monkeypatch):
    now = 10.0
    monkeypatch.setattr("t_bot.telegram_outbox.time", lambda: now)
    store.notify(5, "reply")
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [NetworkError("temporary"), NetworkError("temporary"), None]
    await outbox_adapter.flush()
    now += 0.5
    await outbox_adapter.flush()
    assert send.await_count == 1
    now += 0.5
    await outbox_adapter.flush()
    now += 1.0
    await outbox_adapter.flush()
    assert send.await_count == 2
    now += 1.0
    await outbox_adapter.flush()
    assert send.await_count == 3
    assert store.pending_messages() == []


async def test_confirmed_chunk_is_not_resent_after_sqlite_recovers(
    outbox_adapter, store, monkeypatch
):
    store.notify(5, "а" * 3500 + "далі")
    record_progress = store.record_outbox_progress
    errors_left = 2

    def record_or_fail(message_id, next_part, *, complete):
        nonlocal errors_left
        if errors_left:
            errors_left -= 1
            raise sqlite3.OperationalError("temporary failure")
        record_progress(message_id, next_part, complete=complete)

    monkeypatch.setattr(store, "record_outbox_progress", record_or_fail)
    send = outbox_adapter.application.bot.send_message
    for _ in range(2):
        with pytest.raises(sqlite3.OperationalError):
            await outbox_adapter.flush()
        send.assert_awaited_once_with(chat_id=5, text="а" * 3500)
        assert store.pending_messages()[0]["next_part"] == 0
    await outbox_adapter.flush()
    assert [call.kwargs["text"] for call in send.await_args_list] == ["а" * 3500, "далі"]
    assert store.pending_messages() == []


async def test_close_persists_confirmed_chunk_despite_backoff(outbox_adapter, store, monkeypatch):
    store.notify(5, "доставлено")
    record_progress = store.record_outbox_progress
    fail = True

    def record_or_fail(message_id, next_part, *, complete):
        if fail:
            raise sqlite3.OperationalError("temporary failure")
        record_progress(message_id, next_part, complete=complete)

    monkeypatch.setattr(store, "record_outbox_progress", record_or_fail)
    monkeypatch.setattr("t_bot.telegram_outbox.monotonic", lambda: 100.0)
    with pytest.raises(sqlite3.OperationalError):
        await outbox_adapter.flush()
    outbox_adapter.outbox.defer_outbox()
    fail = False
    outbox_adapter.initialized = True
    outbox_adapter.application.shutdown = AsyncMock()
    await outbox_adapter.close()
    outbox_adapter.application.shutdown.assert_awaited_once_with()
    outbox_adapter.application.bot.send_message.assert_awaited_once_with(
        chat_id=5, text="доставлено"
    )
    assert store.pending_messages() == []


async def test_close_still_shuts_down_on_outbox_storage_error(
    outbox_adapter, store, monkeypatch, caplog
):
    def unavailable(now):
        raise sqlite3.OperationalError("storage details not for logs")

    monkeypatch.setattr(store, "ready_messages", unavailable)
    outbox_adapter.initialized = True
    outbox_adapter.application.shutdown = AsyncMock()
    await outbox_adapter.close()
    outbox_adapter.application.shutdown.assert_awaited_once_with()
    assert any(record.message == "telegram.outbox_storage_failed" for record in caplog.records)
    assert "storage details not for logs" not in caplog.text


async def test_new_session_refuses_pending_jobs_and_advances_once(outbox_adapter, store):
    user_id, chat_id, update_id = 1, 5, 707
    generation_key = f"session_generation:{user_id}:{chat_id}"
    store.enqueue(update_id, user_id, chat_id, "pending request")

    with pytest.raises(BotError, match="Спершу завершіть"):
        await outbox_adapter.command("/new", user_id, chat_id)
    assert store.get(generation_key, 0) == 0

    outbox_adapter.jobs.cancel(update_id, user_id, chat_id)
    assert await outbox_adapter.command("/new", user_id, chat_id) == "Розпочато нову сесію."
    assert store.get(generation_key) == 1


async def test_status_reports_jobs_without_calling_ollama(outbox_adapter, store, monkeypatch):
    store.enqueue(708, 1, 5, "pending request")
    models = AsyncMock(side_effect=BotError("offline"))
    monkeypatch.setattr(outbox_adapter.ollama, "models", models)

    status = await outbox_adapter.command("/status", 1, 5)

    models.assert_not_awaited()
    assert "доступність: /models" in status
    assert "Модель:" in status
    assert "Черга:" in status
    assert "708" in status


@pytest.mark.parametrize(
    ("text", "command_text", "queued"),
    [
        ("  «Котра   година?!»  ", "/time", False),
        ("  /START@myBOT argument", "/help", False),
        ("  /status@MYBOT argument", "/status@MYBOT argument", False),
        ("  /help@OtherBot", None, False),
        ("  Котра година була вчора?  ", None, True),
        ("«/TIME»", "/time", False),
        ("«/help»", None, True),
    ],
    ids=[
        "spoken-shortcut",
        "addressed-alias",
        "addressed-command",
        "other-bot",
        "ordinary-task",
        "quoted-clock",
        "quoted-help-is-text",
    ],
)
async def test_message_routing_preserves_shortcuts_and_delivers_only_once(
    outbox_adapter, store, monkeypatch, text, command_text, queued
):
    user_id, chat_id, update_id = 1, -50, 805
    context = SimpleNamespace(bot=SimpleNamespace(username="MyBot", send_message=AsyncMock()))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=SimpleNamespace(text=text),
        update_id=update_id,
    )
    reply = AsyncMock(return_value="Command response")
    monkeypatch.setattr(outbox_adapter, "command", reply)
    await outbox_adapter.handle(update, context)
    await outbox_adapter.handle(update, context)

    messages = [message["text"] for message in store.pending_messages()]
    if command_text is None:
        reply.assert_not_awaited()
    else:
        reply.assert_awaited_once_with(command_text, user_id, chat_id)
        assert messages == ["Command response"]
    if queued:
        assert messages == [f"Задачу {update_id} додано до черги. /cancel {update_id}"]
        assert store.job(update_id)["text"] == text
        assert outbox_adapter.jobs.queue.qsize() == 1
    else:
        assert outbox_adapter.jobs.queue.empty()
        if command_text is None:
            assert not messages
    context.bot.send_message.assert_not_awaited()


@asynccontextmanager
async def _hold_real_writer_lock(store):
    lock_acquired = Event()
    loop_alive = Event()
    writer_results = []

    def hold_writer_lock():
        with sqlite3.connect(store.path) as other:
            other.execute("BEGIN IMMEDIATE")
            lock_acquired.set()
            writer_results.append(loop_alive.wait(timeout=1.0))
            other.rollback()

    writer = Thread(target=hold_writer_lock)
    writer.start()
    try:
        assert await asyncio.to_thread(lock_acquired.wait, 2)
        yield loop_alive, writer_results
    finally:
        loop_alive.set()
        await asyncio.to_thread(writer.join, 2)


async def test_cancel_waits_for_real_writer_lock_without_freezing_event_loop(outbox_adapter, store):
    job_id, command_id, chat_id = 805, 806, -50
    outbox_adapter.jobs.submit(job_id, 1, chat_id, "queued in a different conversation")
    context = SimpleNamespace(bot=SimpleNamespace(username="MyBot", send_message=AsyncMock()))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=SimpleNamespace(text=f"/cancel {job_id}"),
        update_id=command_id,
    )
    async with _hold_real_writer_lock(store) as (loop_alive, writer_results):
        handling = asyncio.create_task(outbox_adapter.handle(update, context))
        try:
            await asyncio.sleep(0.02)
            loop_alive.set()
            await asyncio.wait_for(handling, 2)
        finally:
            if not handling.done():
                handling.cancel()
                await asyncio.gather(handling, return_exceptions=True)

    assert writer_results == [True], "The bot stalled until a different SQLite writer released"
    assert store.job(job_id)["status"] == "cancelled"
    assert [message["text"] for message in store.pending_messages()].count(
        f"Задачу {job_id} скасовано."
    ) == 1
    context.bot.send_message.assert_not_awaited()


async def test_confirmed_outbox_delivery_waits_for_real_writer_lock_without_resending(
    outbox_adapter, store
):
    store.notify(-51, "reply already confirmed")
    async with _hold_real_writer_lock(store) as (loop_alive, writer_results):
        delivery = asyncio.create_task(outbox_adapter.flush())
        try:
            await asyncio.sleep(0.02)
            loop_alive.set()
            await asyncio.wait_for(delivery, 2)
        finally:
            if not delivery.done():
                delivery.cancel()
                await asyncio.gather(delivery, return_exceptions=True)

    assert writer_results == [True]
    await outbox_adapter.flush()
    assert store.pending_messages() == []
    outbox_adapter.application.bot.send_message.assert_awaited_once_with(
        chat_id=-51, text="reply already confirmed"
    )


async def test_cancel_reports_unconfirmed_status_if_the_database_stays_busy(outbox_adapter, store):
    job_id, command_id, chat_id = 808, 809, -50
    outbox_adapter.jobs.submit(job_id, 1, chat_id, "queued")
    context = SimpleNamespace(bot=SimpleNamespace(username="MyBot", send_message=AsyncMock()))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=SimpleNamespace(text=f"/cancel {job_id}"),
        update_id=command_id,
    )
    original_timeout = store.connection.execute("PRAGMA busy_timeout").fetchone()[0]
    with sqlite3.connect(store.path) as other:
        other.execute("BEGIN IMMEDIATE")
        await asyncio.wait_for(outbox_adapter.handle(update, context), 1)
        other.rollback()

    assert store.connection.execute("PRAGMA busy_timeout").fetchone()[0] == original_timeout
    assert not store.has_update(command_id)
    assert store.job(job_id)["status"] == "queued"
    context.bot.send_message.assert_awaited_once()
    assert "Не вдалося підтвердити" in context.bot.send_message.await_args.kwargs["text"]

    await outbox_adapter.handle(update, context)
    assert store.job(job_id)["status"] == "cancelled"


@pytest.mark.parametrize("slow_text", ["/models", "/model other", "що на екрані"])
async def test_intake_controls_stay_fast_while_external_command_waits(
    outbox_adapter, store, monkeypatch, slow_text
):
    started = asyncio.Event()

    async def stalled(*_args):
        started.set()
        await asyncio.Future()

    def spawn(coroutine, *, update, name):
        return asyncio.create_task(coroutine, name=name)

    outbox_adapter.application.create_task = spawn
    monkeypatch.setattr(outbox_adapter.ollama, "models", stalled)
    monkeypatch.setattr(outbox_adapter.ollama, "require_model", stalled)
    monkeypatch.setattr(outbox_adapter, "send_screenshot", stalled)
    bot = SimpleNamespace(username="MyBot", send_message=AsyncMock())
    context = SimpleNamespace(bot=bot)

    def update(update_id, text, chat_id):
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=1),
            effective_chat=SimpleNamespace(id=chat_id),
            effective_message=SimpleNamespace(text=text),
            update_id=update_id,
        )

    outbox_adapter.jobs.submit(910, 1, 55, "queued task")
    try:
        await asyncio.wait_for(outbox_adapter.receive(update(911, slow_text, 5), context), 1)
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(outbox_adapter.receive(update(912, "/status", 55), context), 1)
        await asyncio.wait_for(outbox_adapter.receive(update(913, "/cancel 910", 55), context), 1)
        await outbox_adapter.receive(update(914, "/models", 5), context)
        assert store.job(910)["status"] == "cancelled"
        assert not store.has_update(914)
        texts = [row["text"] for row in store.pending_messages()]
        assert any("Черга:" in text and "910" in text for text in texts)
        assert any("Цю команду не розпочато" in text for text in texts)
    finally:
        await outbox_adapter._stop_slow_command()

    assert any("Команду перервано" in row["text"] for row in store.pending_messages())
    bot.send_message.assert_not_awaited()


async def test_delayed_chat_does_not_block_other_chats_after_restart(
    outbox_adapter, store, monkeypatch
):
    now = 100.0
    monkeypatch.setattr("t_bot.telegram_outbox.time", lambda: now)
    store.notify(5, "first")
    store.notify(5, "second")
    store.notify(6, "independent")
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [NetworkError("offline"), None]
    await outbox_adapter.flush()
    assert [call.kwargs["text"] for call in send.await_args_list] == ["first", "independent"]
    reopened = Store(store.path)
    try:
        outbox_adapter.outbox.store = reopened
        send.reset_mock(side_effect=True)
        await outbox_adapter.flush()
        send.assert_not_awaited()
        now += 1
        await outbox_adapter.flush()
        assert [call.kwargs["text"] for call in send.await_args_list] == ["first", "second"]
    finally:
        outbox_adapter.outbox.store = store
        reopened.close()


async def test_delayed_chat_backlog_does_not_consume_next_batch(outbox_adapter, store):
    for _ in range(25):
        store.notify(5, "blocked")
    store.notify(6, "ready")
    send = outbox_adapter.application.bot.send_message
    send.side_effect = [NetworkError("offline"), None]
    await outbox_adapter.flush()
    await outbox_adapter.flush()
    assert [call.kwargs["chat_id"] for call in send.await_args_list] == [5, 6]


async def test_model_change_retries_without_blocking_and_rolls_back_audit_failure(
    outbox_adapter, store, monkeypatch
):
    monkeypatch.setattr(outbox_adapter.ollama, "require_model", AsyncMock())
    async with _hold_real_writer_lock(store) as (alive, results):
        command = asyncio.create_task(outbox_adapter.command("/model first", 1, 5))
        await asyncio.sleep(0.02)
        alive.set()
        await command
    assert results == [True]

    def reject(*args):
        raise sqlite3.IntegrityError("audit failed")

    monkeypatch.setattr(store, "audit", reject)
    with pytest.raises(sqlite3.IntegrityError):
        await outbox_adapter.command("/model second", 1, 5)
    assert store.get("model:root") == "first"


async def test_build_sends_one_document_and_short_summary(outbox_adapter, components, monkeypatch):
    import json

    report = {
        "id": "a" * 32,
        "user_id": 1,
        "extension_id": "demo",
        "stage": "completed",
        "status": "active",
        "events": ["дані" * 20000],
    }
    await components[1].team.save(report)
    upload = AsyncMock(return_value=SimpleNamespace(message_id=123))
    outbox_adapter.application.bot.send_document = upload
    summary = await outbox_adapter.command("/build " + report["id"], 1, 5)
    assert "active" in summary and len(chunks(summary)) == 1
    document = upload.await_args.kwargs["document"]
    assert document.filename == "report.json"
    assert json.loads(document.input_file_content) == report
    monkeypatch.setattr(outbox_adapter.settings, "attachment_max_bytes", 1024)
    assert "ліміт" in await outbox_adapter.command("/build " + report["id"], 1, 5)
    upload.assert_awaited_once()
