import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram.error import NetworkError

from t_bot.errors import BotError
from t_bot.incoming_documents import (
    IncomingDocuments,
    PendingDocument,
    download_document,
    read_document_body,
)
from t_bot.jobs import Jobs
from t_bot.telegram import TelegramAdapter


def document(name="notes.zip", size=4, file_id="opaque-id"):
    return SimpleNamespace(file_id=file_id, file_name=name, file_size=size)


@pytest.fixture
def uploads(settings, store):
    return IncomingDocuments(settings, store)


async def test_document_needs_confirmation_and_is_saved_as_bytes(uploads, store, monkeypatch):
    fetch = AsyncMock(return_value=bytearray(b"\x00zip"))
    monkeypatch.setattr("t_bot.incoming_documents.download_document", fetch)
    await uploads.offer(12, 1, 1, document())
    target = uploads.settings.filesystem_root / "incoming/notes.zip"
    assert not target.exists()
    fetch.assert_not_awaited()
    assert "notes.zip (4 байтів)" in store.pending_messages()[0]["text"]
    code = uploads.pending[1].code
    await uploads.offer(12, 1, 1, document("different.zip"))
    assert uploads.pending[1].code == code

    result = await uploads.confirm([code], 1, 1, object())
    assert target.read_bytes() == b"\x00zip"
    assert target.stat().st_mode & 0o777 == 0o600
    assert "incoming/notes.zip" in result
    with pytest.raises(BotError, match="прострочений"):
        await uploads.confirm([code], 1, 1, object())
    fetch.assert_awaited_once()


async def test_incoming_upload_rejects_unlisted_owner_groups_and_other_users(uploads, monkeypatch):
    fetch = AsyncMock()
    monkeypatch.setattr("t_bot.incoming_documents.download_document", fetch)
    with pytest.raises(BotError, match="приватному"):
        await uploads.offer(10, 1, -100, document())
    await uploads.offer(11, 1, 1, document())
    code = uploads.pending[1].code
    uploads.settings.allowed_user_ids = {1, 2}
    with pytest.raises(BotError, match="прострочений"):
        await uploads.confirm([code], 2, 2, object())
    uploads.settings.allowed_user_ids = set()
    assert uploads.settings.allows(99)
    with pytest.raises(BotError, match="приватному"):
        await uploads.confirm([code], 1, 1, object())
    fetch.assert_not_awaited()


@pytest.mark.parametrize(
    "name,size",
    [
        ("../notes", 4),
        ("a/b", 4),
        (".env", 4),
        (None, 4),
        ("a\nb", 4),
        ("notes", None),
        ("notes", 0),
        ("notes", 20_000_001),
    ],
)
async def test_rejected_metadata_never_creates_a_pending_upload(uploads, store, name, size):
    await uploads.offer(12, 1, 1, document(name, size))
    assert not uploads.pending
    assert "/savefile" not in store.pending_messages()[0]["text"]
    assert not (uploads.settings.filesystem_root / "incoming").exists()


async def test_expired_document_cannot_be_downloaded(uploads, monkeypatch):
    fetch = AsyncMock()
    monkeypatch.setattr("t_bot.incoming_documents.download_document", fetch)
    now = 1.0
    monkeypatch.setattr("t_bot.incoming_documents.monotonic", lambda: now)
    await uploads.offer(12, 1, 1, document())
    code = uploads.pending[1].code
    now += 301
    with pytest.raises(BotError, match="прострочений"):
        await uploads.confirm([code], 1, 1, object())
    fetch.assert_not_awaited()


async def test_document_does_not_replace_an_existing_file(uploads, monkeypatch):
    target = uploads.settings.filesystem_root / "incoming/notes.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"existing")
    monkeypatch.setattr(
        "t_bot.incoming_documents.download_document", AsyncMock(return_value=bytearray(b"test"))
    )
    await uploads.offer(12, 1, 1, document())
    with pytest.raises(BotError, match="не перезаписано"):
        await uploads.confirm([uploads.pending[1].code], 1, 1, object())
    assert target.read_bytes() == b"existing"
    assert list(target.parent.iterdir()) == [target]


async def test_telegram_api_error_never_surfaces_url_or_token():
    pending = PendingDocument("opaque-id", "test.zip", 4, "code", 100)
    bot = SimpleNamespace(
        token="123:private-token",
        get_file=AsyncMock(side_effect=NetworkError("https://example.test/bot123:private-token")),
    )
    with pytest.raises(BotError, match="із Telegram") as exc:
        await download_document(bot, pending)
    assert "private-token" not in str(exc.value)


@pytest.mark.parametrize(
    "file_path",
    [
        "/tmp/file",
        "https://example.test/file/bot123:test/bytes",
        "https://api.telegram.org/file/bot123:wrong/bytes",
    ],
)
async def test_download_requires_the_expected_telegram_file_url(file_path, monkeypatch):
    pending = PendingDocument("opaque-id", "test.zip", 4, "code", 100)
    bot = SimpleNamespace(
        token="123:test",
        get_file=AsyncMock(return_value=SimpleNamespace(file_path=file_path, file_size=4)),
    )
    read_body = AsyncMock()
    monkeypatch.setattr("t_bot.incoming_documents.read_document_body", read_body)
    with pytest.raises(BotError, match="метадані"):
        await download_document(bot, pending)
    read_body.assert_not_awaited()


@pytest.mark.parametrize(
    "pieces,valid", [([b"ab", b"cd"], True), ([b"abcdef"], False), ([b"ab"], False)]
)
async def test_stream_checks_exact_length_before_a_file_can_be_written(monkeypatch, pieces, valid):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for section in pieces:
                yield section

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Body()))
    client = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr("t_bot.incoming_documents.httpx.AsyncClient", lambda **kwargs: client)
    url = httpx.URL("https://api.telegram.org/file/bot123:test/sample")
    if valid:
        assert await read_document_body(url, 4) == b"abcd"
    else:
        with pytest.raises(BotError, match="Розмір документа"):
            await read_document_body(url, 4)


async def test_telegram_document_and_confirmation_do_not_enqueue_agent_job(
    settings, store, components, monkeypatch
):
    runtime, extensions, _, control = components
    adapter = TelegramAdapter(
        settings, store, runtime.ollama, extensions, Jobs(settings, store, runtime), control
    )
    fetch = AsyncMock(return_value=bytearray(b"test"))
    monkeypatch.setattr("t_bot.incoming_documents.download_document", fetch)
    bot = SimpleNamespace(username="mybot", send_message=AsyncMock())
    adapter.application = SimpleNamespace(
        bot=bot,
        create_task=lambda coro, **_: asyncio.create_task(coro),
    )
    context = SimpleNamespace(bot=bot)

    def update(update_id, message):
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=1),
            effective_chat=SimpleNamespace(id=1),
            effective_message=message,
            update_id=update_id,
        )

    await adapter.receive_document(update(180, SimpleNamespace(document=document())), context)
    fetch.assert_not_awaited()
    code = adapter.incoming_documents.pending[1].code
    try:
        await adapter.receive(update(181, SimpleNamespace(text=f"/savefile {code}")), context)
        await asyncio.wait_for(asyncio.shield(adapter._command_lanes["upload"][1]), 2)
        assert adapter.jobs.queue.empty()
        assert (settings.filesystem_root / "incoming/notes.zip").read_bytes() == b"test"
        assert any("Збережено:" in msg["text"] for msg in store.pending_messages())
    finally:
        await adapter._stop_slow_command()


async def test_download_accepts_fresh_telegram_file_url_and_expected_size(monkeypatch):
    pending = PendingDocument("opaque-id", "test.zip", 4, "code", 100)
    url = "https://api.telegram.org/file/bot123:test/documents/file_1.zip"
    bot = SimpleNamespace(
        token="123:test",
        get_file=AsyncMock(return_value=SimpleNamespace(file_path=url, file_size=4)),
    )
    body = AsyncMock(return_value=bytearray(b"test"))
    monkeypatch.setattr("t_bot.incoming_documents.read_document_body", body)
    assert await download_document(bot, pending) == b"test"
    body.assert_awaited_once_with(httpx.URL(url), 4)


async def test_two_confirmations_for_same_name_cannot_replace_the_winner(uploads, monkeypatch):
    uploads.settings.allowed_user_ids = {1, 2}
    await uploads.offer(12, 1, 1, document(file_id="first"))
    await uploads.offer(13, 2, 2, document(file_id="other"))

    async def download(_bot, pending):
        return bytearray(pending.file_id[:4].encode())

    monkeypatch.setattr("t_bot.incoming_documents.download_document", download)
    outcomes = await asyncio.gather(
        uploads.confirm([uploads.pending[1].code], 1, 1, object()),
        uploads.confirm([uploads.pending[2].code], 2, 2, object()),
        return_exceptions=True,
    )
    assert len([result for result in outcomes if isinstance(result, str)]) == 1
    assert len([result for result in outcomes if isinstance(result, BotError)]) == 1
    directory = uploads.settings.filesystem_root / "incoming"
    assert (directory / "notes.zip").read_bytes() in {b"firs", b"othe"}
    assert [path.name for path in directory.iterdir()] == ["notes.zip"]
