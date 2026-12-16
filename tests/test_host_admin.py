import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from t_bot.config import HostService, Settings
from t_bot.errors import BotError
from t_bot.host_admin import HostAdmin
from t_bot.jobs import Jobs
from t_bot.telegram import TelegramAdapter


@pytest.fixture
def host(settings, store):
    settings.host_services = {"ollama": HostService(name="ollama.service", restart=True)}
    return HostAdmin(settings, store)


@pytest.mark.parametrize("actor, chat", [(99, 99), (1, -100), (1, 2)])
async def test_host_commands_require_an_explicit_operator_in_private_chat(
    host, actor, chat, monkeypatch
):
    backend = AsyncMock()
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    with pytest.raises(BotError, match="приваті"):
        await host.dispatch("/service", ["restart", "ollama"], actor, chat)
    backend.assert_not_awaited()


async def test_open_mode_does_not_enable_host_commands(host):
    host.settings.allowed_user_ids = set()
    assert host.settings.allows(99)
    with pytest.raises(BotError, match="ALLOWED_USER_IDS"):
        await host.dispatch("/health", [], 99, 99)


def test_host_config_accepts_only_fixed_service_targets(monkeypatch):
    config = {"ollama": {"name": "ollama.service", "scope": "user"}}
    monkeypatch.setenv("HOST_SERVICES", json.dumps(config))
    assert Settings(_env_file=None).host_services["ollama"].scope == "user"
    for invalid in ("--global", "bad name", "/another/path"):
        config["ollama"]["name"] = invalid
        monkeypatch.setenv("HOST_SERVICES", json.dumps(config))
        with pytest.raises(ValidationError):
            Settings(_env_file=None)


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Supported Unix hosts only")
async def test_real_read_only_host_metrics_without_a_model(host):
    status = await host.dispatch("/health", [], 1, 1)
    for field in ("Аптайм", "Навантаження", "RAM", "Диск"):
        assert field in status


async def test_service_restart_is_confirmed_once_by_original_operator(host, monkeypatch):
    host.settings.allowed_user_ids = {1, 2}
    monkeypatch.setattr("t_bot.host_admin.sys", SimpleNamespace(platform="linux"))
    backend = AsyncMock(return_value="LoadState=loaded\nActiveState=active\n")
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    prompt = await host.dispatch("/service", ["restart", "ollama"], 1, 1)
    code = prompt.split()[-1]
    backend.assert_not_awaited()

    for actor, chat in ((2, 2), (1, -44)):
        with pytest.raises(BotError):
            await host.dispatch("/service", ["confirm", code], actor, chat)
    backend.assert_not_awaited()

    result = await host.dispatch("/service", ["confirm", code], 1, 1)
    assert result == "ollama: перезапуск підтверджено, служба запущена."
    assert backend.await_args_list[0].args[0][-3:] == ["restart", "--", "ollama.service"]
    assert "show" in backend.await_args_list[1].args[0]
    with pytest.raises(BotError, match="прострочений"):
        await host.dispatch("/service", ["confirm", code], 1, 1)
    assert backend.await_count == 2


async def test_operator_must_opt_each_service_into_restart(host, monkeypatch):
    host.settings.host_services["read_only"] = HostService(name="atd.service")
    backend = AsyncMock()
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    with pytest.raises(BotError, match="не дозволено"):
        await host.dispatch("/service", ["restart", "read_only"], 1, 1)
    with pytest.raises(BotError, match="не налаштовано"):
        await host.dispatch("/service", ["restart", "unlisted"], 1, 1)
    backend.assert_not_awaited()


async def test_restart_code_expires_and_failed_restart_is_not_repeated(host, monkeypatch):
    now = 1.0
    monkeypatch.setattr("t_bot.host_admin.monotonic", lambda: now)
    monkeypatch.setattr("t_bot.host_admin.sys", SimpleNamespace(platform="linux"))
    backend = AsyncMock(side_effect=BotError("manager failure"))
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    code = (await host.dispatch("/service", ["restart", "ollama"], 1, 1)).split()[-1]
    now += 91
    with pytest.raises(BotError, match="прострочений"):
        await host.dispatch("/service", ["confirm", code], 1, 1)
    backend.assert_not_awaited()

    new_code = (await host.dispatch("/service", ["restart", "ollama"], 1, 1)).split()[-1]
    with pytest.raises(BotError, match="не підтверджено"):
        await host.dispatch("/service", ["confirm", new_code], 1, 1)
    with pytest.raises(BotError, match="прострочений"):
        await host.dispatch("/service", ["confirm", new_code], 1, 1)
    backend.assert_awaited_once()


async def test_macos_service_arguments_and_state_are_explicit(host, monkeypatch):
    host.settings.host_services["ollama"] = HostService(name="homebrew.mxcl.ollama", restart=True)
    monkeypatch.setattr("t_bot.host_admin.sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr("t_bot.host_admin.os.getuid", lambda: 501)
    backend = AsyncMock(side_effect=["", "service = {\n\tstate = running\n}"])
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    code = (await host.dispatch("/service", ["restart", "ollama"], 1, 1)).split()[-1]
    assert "служба запущена" in await host.dispatch("/service", ["confirm", code], 1, 1)
    assert backend.await_args_list[0].args[0] == [
        "/bin/launchctl",
        "kickstart",
        "-k",
        "gui/501/homebrew.mxcl.ollama",
    ]
    assert backend.await_args_list[1].args[0] == [
        "/bin/launchctl",
        "print",
        "gui/501/homebrew.mxcl.ollama",
    ]


async def test_logs_read_only_configured_file_and_redact(host, tmp_path):
    service_log = tmp_path / "service.log"
    service_log.write_text(
        "older line\n"
        "Ollama started\n"
        "Authorization: Bearer private-example\n"
        "password=example-pass\n"
        f"using {host.settings.telegram_bot_token.get_secret_value()}\n",
        encoding="utf-8",
    )
    host.settings.host_services["ollama"].log_file = service_log
    answer = await host.dispatch("/logs", ["ollama", "4"], 1, 1)
    assert "Ollama started" in answer
    assert "older line" not in answer
    assert "private-example" not in answer
    assert "example-pass" not in answer
    assert host.settings.telegram_bot_token.get_secret_value() not in answer
    with pytest.raises(BotError, match="не налаштовано"):
        await host.dispatch("/logs", [str(service_log)], 1, 1)


async def test_linux_user_logs_select_only_the_configured_unit(host, monkeypatch):
    monkeypatch.setattr("t_bot.host_admin.sys", SimpleNamespace(platform="linux"))
    backend = AsyncMock(return_value="ready")
    monkeypatch.setattr("t_bot.host_admin.host_command", backend)
    assert await host.dispatch("/logs", ["ollama", "5"], 1, 1) == "ready"
    command = backend.await_args.args[0]
    assert "--user" in command
    assert "--user-unit=ollama.service" in command
    assert "--lines=5" in command


async def test_telegram_host_lane_does_not_wait_for_stalled_ollama(settings, store, components):
    runtime, extensions, _, control = components
    adapter = TelegramAdapter(
        settings, store, runtime.ollama, extensions, Jobs(settings, store, runtime), control
    )
    started = asyncio.Event()

    async def stalled():
        started.set()
        await asyncio.Future()

    def spawn(coroutine, *, update, name):
        return asyncio.create_task(coroutine, name=name)

    adapter.application = SimpleNamespace(create_task=spawn)
    adapter.ollama.models = stalled
    adapter.host.health = AsyncMock(return_value="Host is alive")
    bot = SimpleNamespace(username="mybot")
    context = SimpleNamespace(bot=bot)

    def update(update_id, text):
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=1),
            effective_chat=SimpleNamespace(id=1),
            effective_message=SimpleNamespace(text=text),
            update_id=update_id,
        )

    try:
        await adapter.receive(update(200, "/models"), context)
        await asyncio.wait_for(started.wait(), 1)
        await adapter.receive(update(201, "/health"), context)
        await asyncio.wait_for(asyncio.shield(adapter._command_lanes["host"][1]), 1)
        assert any(row["text"] == "Host is alive" for row in store.pending_messages())
    finally:
        await adapter._stop_slow_command()
