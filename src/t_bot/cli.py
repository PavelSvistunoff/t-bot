import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, suppress
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from t_bot.config import Settings
from t_bot.errors import BotError
from t_bot.logging_setup import configure_logging


def validation_error_message(error: ValidationError) -> str:
    """Name invalid settings without exposing Pydantic input values or validator exceptions."""
    hints = {
        "int_parsing": "очікується ціле число",
        "int_type": "очікується ціле число",
        "greater_than": "значення має бути додатним",
        "greater_than_equal": "значення менше дозволеного мінімуму",
        "less_than_equal": "значення перевищує дозволений максимум",
        "list_type": "очікується JSON-список",
        "value_error": "недопустиме значення",
    }
    lines = ["Помилка конфігурації/даних запуску:"]
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        name = item["loc"][0] if item["loc"] else None
        label = str(name).upper() if name in Settings.model_fields else "Дані запуску"
        lines.append(f"{label}: {hints.get(item['type'], 'некоректний тип або формат')}")
    return "\n".join(lines)


async def doctor(settings: Settings, *, check_telegram: bool = False) -> int:
    from t_bot.ollama import Ollama
    from t_bot.sandbox import Sandbox

    configured = bool(settings.telegram_bot_token.get_secret_value())
    print(
        "Telegram config:", "set (getMe перевіряється під час запуску)" if configured else "missing"
    )
    if configured and not settings.allowed_user_ids:
        print("Увага: порожній ALLOWED_USER_IDS відкриває доступ усім.")

    telegram_ok = configured
    if check_telegram and configured:
        from t_bot.telegram_connection import probe_telegram

        try:
            await probe_telegram(settings)
            print("Telegram getMe: OK")
        except BotError as exc:
            print(exc)
            telegram_ok = False

    isolated = await Sandbox(settings).ready()
    print("OS sandbox:", "OK" if isolated else "UNAVAILABLE (extensions disabled)")

    ollama = Ollama(settings.ollama_base_url, settings.model_timeout_seconds)
    try:
        try:
            models = await ollama.models()
        except BotError:
            print("Ollama: UNAVAILABLE")
            print("Default model: не перевірено")
            return 1
        print("Ollama: OK; models:", ", ".join(models))
        try:
            await ollama.require_model(settings.default_model)
        except BotError as exc:
            print("Default model:", exc)
            return 1
        print("Default model: OK")
        return 0 if isolated and telegram_ok else 1
    finally:
        await ollama.close()


def backup(settings: Settings, destination: Path) -> None:
    from t_bot.store import Store
    from t_bot.supervisor import process_lock

    if destination.is_symlink():
        raise BotError("Шлях резервної копії не може бути символічним посиланням.")
    destination = destination.resolve()
    protected = (
        settings.data_dir,
        settings.extensions_dir,
        settings.filesystem_root,
        settings.sqlite_database_dir,
    )
    if any(path is not None and destination.is_relative_to(path) for path in protected):
        raise BotError("Резервну копію слід зберігати поза робочими каталогами та FILESYSTEM_ROOT.")
    # Hold both locks in supervisor-first order: no worker or automatic restart can race the copy.
    with (
        process_lock(settings.data_dir / "supervisor.lock"),
        process_lock(settings.data_dir / "worker.lock"),
    ):
        if destination.exists():
            raise BotError("Шлях резервної копії вже існує.")
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(prefix=".t-bot-backup-", dir=destination.parent) as name:
            staging = Path(name)
            state = settings.data_dir / "state.sqlite3"
            if state.exists() or state.is_symlink():
                copy_database(state, staging / state.name)
            else:
                # Preserve the valid empty snapshot when the bot has not run yet.
                with closing(Store(staging / state.name)):
                    pass
            sessions = settings.data_dir / "sessions.sqlite3"
            if sessions.exists() or sessions.is_symlink():
                copy_database(sessions, staging / sessions.name)
            shutil.copytree(settings.extensions_dir, staging / "extensions", ignore=reject_symlinks)
            team_runs = settings.data_dir / "team_runs"
            if team_runs.exists() or team_runs.is_symlink():
                if team_runs.is_symlink():
                    raise BotError("Резервна копія не підтримує посилання у службових каталогах.")
                shutil.copytree(team_runs, staging / "team_runs", ignore=reject_symlinks)
            (staging / "metadata.json").write_text(
                json.dumps({"created": datetime.now(UTC).isoformat(), "schema": 1}),
                encoding="utf-8",
            )
            # An exclusive reservation prevents replacing a pre-existing destination.
            destination.mkdir(exist_ok=False, mode=0o700)
            try:
                staging.replace(destination)
            except OSError:
                with suppress(OSError):
                    destination.rmdir()
                raise
    print(destination)


def copy_database(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise BotError("Резервна копія приймає лише звичайні файли SQLite.")
    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db,
        closing(sqlite3.connect(destination)) as target,
    ):
        db.backup(target)
        if target.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise BotError("SQLite не підтвердила цілісність резервної копії.")


def reject_symlinks(directory: str, names: list[str]) -> list[str]:
    if any((Path(directory) / name).is_symlink() for name in names):
        raise BotError("Резервна копія не підтримує посилання у службових каталогах.")
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram + Google ADK + Ollama (без Docker)")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "worker", "stop"):
        subcommands.add_parser(name)
    doctor_parser = subcommands.add_parser("doctor")
    doctor_parser.add_argument("--telegram", action="store_true", help="Check Telegram getMe")
    backup_parser = subcommands.add_parser("backup")
    backup_parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    configure_logging()
    try:
        settings = Settings()
        settings.prepare_directories()
        if args.command == "run":
            from t_bot.supervisor import supervise

            settings.require_telegram()
            code = asyncio.run(supervise(settings))
        elif args.command == "worker":
            from t_bot.application import run_worker

            code = asyncio.run(run_worker(settings))
        elif args.command == "doctor":
            code = asyncio.run(doctor(settings, check_telegram=args.telegram))
        elif args.command == "stop":
            from t_bot.supervisor import stop_supervisor

            stop_supervisor(settings)
            code = 0
        else:
            backup(settings, args.destination)
            code = 0
    except ValidationError as exc:
        print(validation_error_message(exc))
        code = 1
    except (BotError, ValueError, OSError) as exc:
        # Pydantic errors can include secret input values, so do not print validation reprs.
        print(
            str(exc)
            if isinstance(exc, BotError)
            else f"Помилка конфігурації/запуску: {type(exc).__name__}"
        )
        code = 1
    except KeyboardInterrupt:
        code = 0
    except Exception as exc:
        # Provider exceptions can embed tokens and URLs; report only their class at this boundary.
        print(f"Не вдалося запустити застосунок: {type(exc).__name__}")
        code = 1
    raise SystemExit(code)
