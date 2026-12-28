from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.error import BadRequest, Conflict, InvalidToken, NetworkError, TimedOut

from t_bot.cli import doctor
from t_bot.errors import BotError
from t_bot.ollama import Ollama
from t_bot.sandbox import Sandbox
from t_bot.telegram import TelegramAdapter
from t_bot.telegram_connection import connection_error, probe_telegram

SECRET = "https://api.telegram.org/bot123:PRIVATE_TOKEN/getMe"


@pytest.mark.parametrize(
    ("error_type", "expected"),
    [
        (TimedOut, "TimedOut"),
        (NetworkError, "Мережева помилка"),
        (InvalidToken, "TELEGRAM_BOT_TOKEN"),
        (Conflict, "інший екземпляр"),
        (BadRequest, "BadRequest"),
    ],
)
def test_connection_error_does_not_leak_provider_data(error_type, expected):
    message = str(connection_error("getMe", error_type(SECRET)))
    assert "getMe" in message and expected in message
    assert "PRIVATE_TOKEN" not in message


def adapter_with_application():
    # Unit-test the startup boundary without constructing a live HTTP client.
    adapter = object.__new__(TelegramAdapter)
    adapter.initialized = False
    adapter.sender = None
    adapter._stop_slow_command = AsyncMock()
    adapter.outbox = SimpleNamespace(drain=AsyncMock())
    adapter.application = SimpleNamespace(
        initialize=AsyncMock(),
        start=AsyncMock(),
        updater=SimpleNamespace(start_polling=AsyncMock()),
        bot=SimpleNamespace(shutdown=AsyncMock()),
        shutdown=AsyncMock(),
    )
    return adapter


async def test_initialize_timeout_reports_getme_and_closes_partial_client():
    adapter = adapter_with_application()
    adapter.application.initialize.side_effect = TimedOut(SECRET)
    with pytest.raises(BotError, match="getMe") as error:
        await adapter.start()
    assert "PRIVATE_TOKEN" not in str(error.value)
    assert not adapter.initialized
    adapter.application.start.assert_not_awaited()
    await adapter.close()
    adapter.application.bot.shutdown.assert_awaited_once()
    adapter.application.shutdown.assert_awaited_once()


async def test_bootstrap_timeout_reports_polling():
    adapter = adapter_with_application()
    adapter.application.updater.start_polling.side_effect = TimedOut(SECRET)
    with pytest.raises(BotError, match="polling / bootstrap") as error:
        await adapter.start()
    assert "PRIVATE_TOKEN" not in str(error.value)
    assert adapter.initialized and adapter.sender is None
    adapter.application.updater.start_polling.assert_awaited_once_with(drop_pending_updates=False)


@pytest.mark.parametrize("failure", [None, TimedOut(SECRET), InvalidToken(SECRET)])
async def test_probe_only_initializes_bot_and_redacts_failure(settings, monkeypatch, failure):
    bot = MagicMock()
    bot.__aenter__ = AsyncMock(side_effect=failure)
    bot.__aexit__ = AsyncMock(return_value=None)
    factory = MagicMock(return_value=bot)
    monkeypatch.setattr("t_bot.telegram_connection.Bot", factory)
    monkeypatch.setattr("t_bot.telegram_connection.HTTPXRequest", MagicMock())
    if failure:
        with pytest.raises(BotError, match="getMe") as error:
            await probe_telegram(settings)
        assert "PRIVATE_TOKEN" not in str(error.value)
    else:
        await probe_telegram(settings)
    bot.__aenter__.assert_awaited_once()
    bot.send_message.assert_not_called()
    bot.delete_webhook.assert_not_called()
    bot.get_updates.assert_not_called()


async def test_doctor_telegram_failure_does_not_hide_other_checks(settings, monkeypatch, capsys):
    monkeypatch.setattr(
        "t_bot.telegram_connection.probe_telegram",
        AsyncMock(side_effect=BotError("Telegram getMe: TimedOut")),
    )
    monkeypatch.setattr(Sandbox, "ready", AsyncMock(return_value=True))
    monkeypatch.setattr(Ollama, "models", AsyncMock(return_value=[settings.default_model]))
    monkeypatch.setattr(Ollama, "require_model", AsyncMock())
    assert await doctor(settings, check_telegram=True) == 1
    output = capsys.readouterr().out
    assert "Telegram getMe: TimedOut" in output
    assert "Ollama: OK" in output and "OS sandbox: OK" in output
    assert settings.telegram_bot_token.get_secret_value() not in output
