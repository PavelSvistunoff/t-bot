import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from google.adk.models.base_llm import BaseLlm
from test_conversational_continuation import declarations, tool_call
from test_extension_team import SOURCE, TESTS, artifact, research, spec

from t_bot.errors import BotError
from t_bot.manifest import Manifest
from t_bot.runtime import Invocation, current_invocation
from t_bot.spec_approval import SpecApprovals

pytestmark = pytest.mark.team


@pytest.mark.parametrize("mode", ["extend", "rewrite", "invalid"])
async def test_update_never_creates_an_unknown_id(components, mode):
    runtime, extensions, _, _ = components
    token = current_invocation.set(Invocation(1, 1, 101))
    try:
        result = await runtime.update_extension("unknown", "Change behavior", mode)
    finally:
        current_invocation.reset(token)
    assert "error" in result
    assert not (extensions.settings.extensions_dir / "unknown").exists()


@pytest.mark.sandbox
@pytest.mark.parametrize("mode", ["extend", "rewrite", "regression"])
async def test_adk_updates_installed_tool_in_place(components, settings, monkeypatch, mode):
    runtime, extensions, _, _ = components
    research(extensions.team, monkeypatch)
    monkeypatch.setattr(runtime.ollama, "require_model", AsyncMock())
    settings.extension_team_max_rounds = 1
    settings.extension_team_recovery_enabled = False
    initial = artifact()["manifest"]
    initial.update(model="installed", permissions=[], permission_policy="enforced")
    old_source = SOURCE.replace("number * 2", "abs(number) * 2")
    old_tests = (
        TESTS
        + """
    def test_negative(self):
        self.assertEqual(extension.invoke({"number": -1}), {"doubled": 2})
"""
    )
    previous = await extensions.install(
        Manifest.model_validate(initial), old_source, 1, tests=old_tests
    )
    directory = extensions.directory(previous.manifest)
    addition = old_source.replace(
        'return {"doubled":',
        'if number == 100:\n        return {"doubled": 200, "limit": True}\n    return {"doubled":',
    )
    new_source = addition if mode == "extend" else SOURCE
    new_tests = TESTS + (
        """
    def test_limit(self):
        self.assertTrue(extension.invoke({"number": 100})["limit"])
"""
        if mode == "extend"
        else """
    def test_negative(self):
        self.assertEqual(extension.invoke({"number": -1}), {"doubled": -2})
"""
    )

    async def ask(role, model, context, schema):
        if role == "Developer":
            assert old_source in context and "installed" in context
            result = artifact()
            result["manifest"]["model"] = "installed"
            result["source"] = new_source
            return result
        if role == "QA" and "tests" in schema["properties"]:
            qa_context = json.JSONDecoder().raw_decode(context)[0]
            assert qa_context["installed_tests"] == (old_tests if mode == "extend" else "")
            return {"tests": new_tests, "notes": "Verify new behavior"}
        if role in {"QA", "Reviewer"}:
            return {"decision": "approve", "findings": []}
        if "queries" in schema["properties"]:
            return {"queries": ["Python docs"]}
        return spec()

    monkeypatch.setattr(extensions.team.roles, "ask", ask)

    class UpdateModel(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            assert "update_extension" in declarations(llm_request)
            yield tool_call(
                "update_extension",
                {
                    "extension_id": "doubler",
                    "request": "Double integers",
                    "mode": "rewrite" if mode == "rewrite" else "extend",
                },
            )

    model = UpdateModel(model="offline-fixture")
    monkeypatch.setattr(runtime, "model", lambda _: model)
    if mode == "regression":
        with pytest.raises(BotError, match="не активовано"):
            await runtime.run(1, 1, 101, "Дороби doubler")
        report = extensions.team.report(extensions.team.reports(1)[0]["id"], 1)
        assert "Регресія у чинних тестах" in json.dumps(report, ensure_ascii=False)
        assert extensions.get("doubler") == previous
        assert (directory / "extension.py").read_text() == old_source
        assert (directory / "tests.py").read_text() == old_tests
        return
    if mode == "rewrite":
        response = await approve_rewrite(runtime, monkeypatch)
    else:
        response = await runtime.run(1, 1, 101, "Онови doubler")
    assert "Оновлено doubler" in response
    current = extensions.get("doubler")
    assert current.manifest.permissions == []
    assert current.manifest.model == "installed"
    assert extensions.records(active_only=False) == [current]
    assert (directory / "extension.py").read_text() == new_source
    assert (directory / "tests.py").read_text() == new_tests
    assert {p.name for p in directory.glob("*.py")} == {"extension.py", "tests.py"}
    assert list(directory.glob("*manifest.json")) == [directory / "manifest.json"]
    assert {path.name for path in directory.iterdir()} == {
        "specification.md",
        "extension.py",
        "manifest.json",
        "tests.py",
    }
    files = [path.read_bytes() for path in directory.iterdir()]
    assert len(files) == len(set(files))
    assert not (extensions.team.directory / current.build_id / "artifacts").exists()
    if mode == "extend":
        assert await extensions.invoke(current, {"number": 100}, 1) == {
            "doubled": 200,
            "limit": True,
        }
    else:
        assert await extensions.invoke(current, {"number": -1}, 1) == {"doubled": -2}


@pytest.mark.parametrize("mode", ["extend", "rewrite"])
async def test_direct_telegram_update_is_queued_once_and_keeps_request(
    components, settings, store, monkeypatch, mode
):
    from types import SimpleNamespace

    from t_bot.jobs import Jobs
    from t_bot.telegram import TelegramAdapter

    runtime, extensions, _, control = components
    jobs = Jobs(settings, store, runtime)
    adapter = TelegramAdapter(settings, store, runtime.ollama, extensions, jobs, control)
    request = "Зміни розрахунок.\nЗбережи формат відповіді."
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=1),
        effective_message=SimpleNamespace(text=f"/{mode}@MyBot doubler {request}"),
        update_id=100,
    )
    context = SimpleNamespace(bot=SimpleNamespace(username="mybot"))
    await adapter.handle(update, context)
    await adapter.handle(update, context)
    assert jobs.queue.qsize() == 1
    change = AsyncMock(
        return_value={
            "team_run_id": "a" * 32,
            "manifest": {"id": "doubler"},
            "status": "active",
            "updated": True,
        }
    )
    monkeypatch.setattr(runtime.admin, "update_extension", change)
    response = await runtime.run(1, 1, 100, store.job(100)["text"])
    change.assert_awaited_once_with("doubler", request, mode)
    assert "Оновлено doubler" in response


async def test_incomplete_update_does_not_start_a_build(components):
    runtime, extensions, _, _ = components
    with pytest.raises(BotError, match="/extend ID"):
        await runtime.run(1, 1, 100, "/extend doubler")
    assert not extensions.team.reports(1)


async def approve_rewrite(runtime, monkeypatch):
    approvals = SpecApprovals(runtime.store)
    runtime.admin.approvals = approvals
    notices = asyncio.Queue()
    notify = runtime.store.notify

    def capture(chat_id, text):
        notify(chat_id, text)
        if text.startswith("ТЗ ·"):
            notices.put_nowait(text)

    monkeypatch.setattr(runtime.store, "notify", capture)
    task = asyncio.create_task(runtime.run(1, 1, 101, "/rewrite doubler Double integers"))
    try:
        notice = await asyncio.wait_for(notices.get(), 3)
        code = notice.split("/approve ")[1].split()[0]
        approvals.respond("/approve", f"/approve {code}", 1, 1)
        return await asyncio.wait_for(task, 10)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
