"""Safe diagnostics at the Telegram connection boundary."""

from telegram import Bot
from telegram.error import BadRequest, Conflict, InvalidToken, NetworkError, TelegramError, TimedOut
from telegram.request import HTTPXRequest

from t_bot.config import Settings
from t_bot.errors import BotError


def connection_error(stage: str, error: TelegramError) -> BotError:
    """Never print exception strings: PTB/HTTP errors may contain a bot token."""
    if isinstance(error, TimedOut):
        detail = "Telegram API не відповів вчасно (TimedOut). Перевірте мережу, DNS і проксі."
    elif isinstance(error, InvalidToken):
        detail = "Telegram відхилив токен. Перевірте TELEGRAM_BOT_TOKEN у .env."
    elif isinstance(error, Conflict):
        detail = "Конфлікт Telegram: перевірте, чи не працює інший екземпляр бота."
    elif isinstance(error, BadRequest):
        detail = "Telegram відхилив запит (BadRequest)."
    elif isinstance(error, NetworkError):
        detail = "Мережева помилка Telegram API. Перевірте з’єднання, DNS і проксі."
    else:
        detail = f"Telegram повернув помилку ({type(error).__name__})."
    return BotError(f"Етап Telegram {stage}: {detail}")


async def probe_telegram(settings: Settings) -> None:
    """Only getMe; no polling, webhook changes, or messages."""
    settings.require_telegram()
    try:
        async with Bot(
            token=settings.telegram_bot_token.get_secret_value(),
            request=HTTPXRequest(
                connect_timeout=settings.telegram_connect_timeout_seconds,
                read_timeout=settings.telegram_read_timeout_seconds,
            ),
            get_updates_request=HTTPXRequest(
                connect_timeout=settings.telegram_connect_timeout_seconds,
                read_timeout=settings.telegram_read_timeout_seconds,
            ),
        ):
            pass  # PTB's initialize calls getMe exactly once.
    except TelegramError as error:
        raise connection_error("getMe", error) from error
    except (RuntimeError, ImportError, ValueError) as error:
        raise BotError(
            "Telegram getMe: не вдалося підготувати HTTP-клієнт "
            f"({type(error).__name__}). Перевірте системний проксі."
        ) from error
