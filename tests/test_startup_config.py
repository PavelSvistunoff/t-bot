import sys
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from t_bot.cli import doctor, main
from t_bot.config import Settings
from t_bot.errors import BotError
from t_bot.ollama import Ollama
from t_bot.sandbox import Sandbox


def test_team_large_budgets_are_valid_without_removing_overall_limits():
    settings = Settings(
        _env_file=None,
        extension_team_max_rounds=30,
        extension_team_stage_attempts=20,
        extension_team_max_calls=240,
        extension_team_timeout_seconds=9000,
    )
    assert settings.extension_team_max_rounds == 30
    assert settings.extension_team_stage_attempts == 20
    assert settings.extension_team_max_calls == 240
    assert settings.extension_team_timeout_seconds == 9000


@pytest.mark.parametrize("name", ["extension_team_max_rounds", "extension_team_stage_attempts"])
@pytest.mark.parametrize("value", [0, -1])
def test_team_iteration_limits_must_remain_positive(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_cli_names_invalid_settings_without_exposing_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("t_bot.cli.configure_logging", lambda: None)
    monkeypatch.setattr(sys, "argv", ["t-bot", "run"])
    monkeypatch.setenv("EXTENSION_TEAM_MAX_ROUNDS", "not-a-number-PRIVATE")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://user:TOP_SECRET@example.com")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "PRIVATE_BOT_TOKEN")
    with pytest.raises(SystemExit) as exit:
        main()
    assert exit.value.code == 1
    output = capsys.readouterr().out
    assert "EXTENSION_TEAM_MAX_ROUNDS" in output and "ціле число" in output
    assert "OLLAMA_BASE_URL" in output
    assert "TOP_SECRET" not in output and "PRIVATE" not in output


@pytest.mark.parametrize(
    (
        "token",
        "allowed_users",
        "open_access",
        "sandbox_ready",
        "models",
        "model_error",
        "exit_code",
    ),
    [
        ("123:test", {1}, False, True, ["gemma4:12b"], None, 0),
        ("", {1}, False, False, BotError("HTTP details not public"), None, 1),
        ("123:test", set(), True, True, ["other"], BotError("Модель відсутня."), 1),
        ("123:test", set(), False, True, ["gemma4:12b"], None, 1),
        ("123:test", set(), True, True, ["gemma4:12b"], None, 0),
    ],
)
async def test_doctor_reports_independent_checks(
    settings,
    monkeypatch,
    capsys,
    token,
    allowed_users,
    open_access,
    sandbox_ready,
    models,
    model_error,
    exit_code,
):
    settings = settings.model_copy(
        update={
            "telegram_bot_token": type(settings.telegram_bot_token)(token),
            "allowed_user_ids": allowed_users,
            "allow_open_access": open_access,
        }
    )
    sandbox = AsyncMock(return_value=sandbox_ready)
    list_models = (
        AsyncMock(side_effect=models)
        if isinstance(models, Exception)
        else AsyncMock(return_value=models)
    )
    close = AsyncMock()
    require = AsyncMock(side_effect=model_error)
    monkeypatch.setattr(Sandbox, "ready", sandbox)
    monkeypatch.setattr(Ollama, "models", list_models)
    monkeypatch.setattr(Ollama, "require_model", require)
    monkeypatch.setattr(Ollama, "close", close)

    assert await doctor(settings) == exit_code

    out = capsys.readouterr().out
    assert ("Telegram config: set" if token else "Telegram config: missing") in out
    assert ("OS sandbox: OK" if sandbox_ready else "OS sandbox: UNAVAILABLE") in out
    assert "HTTP details not public" not in out and "123:test" not in out
    assert ("порожній ALLOWED_USER_IDS" in out) == (bool(token) and not allowed_users)
    assert ("Доступ вимкнено" in out) == (bool(token) and not allowed_users and not open_access)
    if isinstance(models, Exception):
        assert "Ollama: UNAVAILABLE" in out
        require.assert_not_awaited()
    else:
        assert "Ollama: OK" in out
        require.assert_awaited_once_with(settings.default_model)
    sandbox.assert_awaited_once()
    close.assert_awaited_once()
