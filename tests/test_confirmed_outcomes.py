import asyncio
import hashlib
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_runtime_no_content import response

from t_bot.build_activation import BuildActivation
from t_bot.build_reports import BuildReports
from t_bot.development_progress import ProgressReporter
from t_bot.errors import BotError
from t_bot.extensions import ExtensionRecord
from t_bot.manifest import Manifest
from t_bot.sqlite_tools import SQLiteTools
from t_bot.task_progress import TurnResponse
from t_bot.telegram import TelegramAdapter


def test_script_without_explicit_begin_rolls_back_every_statement(settings):
    tools = SQLiteTools(settings.data_dir, settings.data_dir / "databases", 2, 100)
    tools.create_database("review.db")
    tools.execute_sql("review.db", "CREATE TABLE notes(id INTEGER)")
    with pytest.raises(BotError):
        tools.execute_sql_script(
            "review.db", "INSERT INTO notes VALUES (1); INSERT INTO missing VALUES (2);"
        )
    assert tools.execute_sql("review.db", "SELECT * FROM notes")["rows"] == []


async def test_activation_report_write_failure_does_not_hide_installed_version(
    settings, monkeypatch
):
    history = BuildReports(settings)
    manifest = Manifest(
        id="example", kind="tool", version=1, description="test", example_usage="test"
    )
    source = "# synthetic test"
    build = {
        "team_run_id": "a" * 32,
        "candidate": {"source": source, "manifest": manifest.model_dump()},
        "tests": "",
    }
    await history.save(
        {
            "id": build["team_run_id"],
            "user_id": 1,
            "extension_id": manifest.id,
            "status": "approved",
            "stage": "completed",
            "candidate": build["candidate"],
        }
    )
    record = ExtensionRecord(manifest=manifest, digest=hashlib.sha256(source.encode()).hexdigest())
    registry = SimpleNamespace(install=AsyncMock(return_value=record), records=lambda: [record])
    original = history.save
    monkeypatch.setattr(history, "save", AsyncMock(side_effect=OSError("disk unavailable")))
    result = await BuildActivation(registry, history).activate(
        build, manifest, 1, ProgressReporter()
    )
    assert result == record
    assert build["report_pending"]
    assert history.report(build["team_run_id"], 1)["status"] == "active"
    assert history.reports(1)[0]["report_pending"]
    settings.allowed_user_ids = {1, 2}
    with pytest.raises(BotError, match="Доступ"):
        history.report(build["team_run_id"], 2)
    assert history.reports(2) == []
    registry.install.assert_awaited_once()
    monkeypatch.setattr(history, "save", original)
    await history.retry_pending_activations()
    assert BuildReports(settings).report(build["team_run_id"], 1)["status"] == "active"


def test_empty_model_response_preserves_actual_clock_result():
    turn = TurnResponse()
    turn.observe(
        response(
            "get_current_datetime",
            {
                "date": "2026-12-28",
                "time": "19:00:00",
                "timezone": "Europe/Kyiv",
                "utc_offset": "+02:00",
                "iso8601": "2026-12-28T19:00:00+02:00",
            },
        )
    )
    assert "19:00:00" in turn.render()


@pytest.mark.parametrize("media", ["file", "screen"])
async def test_confirmed_media_delivery_survives_final_audit_failure(
    settings, store, monkeypatch, media
):
    adapter = object.__new__(TelegramAdapter)
    adapter.settings, adapter.store = settings, store
    send = AsyncMock(return_value=SimpleNamespace(message_id=123))
    adapter.application = SimpleNamespace(bot=SimpleNamespace(send_document=send))
    adapter.screenshot_lock = asyncio.Lock()
    adapter.screen_capture = SimpleNamespace(
        capture=AsyncMock(return_value=SimpleNamespace(width=10, height=20))
    )
    adapter._send_screen_image = AsyncMock(return_value=(SimpleNamespace(message_id=123), "photo"))
    audit = AsyncMock(side_effect=[None, sqlite3.OperationalError("disk unavailable")])
    monkeypatch.setattr(store, "audit_async", audit)
    result = (
        await adapter.send_file(1, 1, "demo.txt", b"test")
        if media == "file"
        else await adapter.send_screenshot(1, 1)
    )
    assert result["status"] == "sent" and result["message_id"] == 123
    assert result["audit_pending"]
    (send if media == "file" else adapter._send_screen_image).assert_awaited_once()


@pytest.mark.parametrize("wrapper", [False, True])
def test_atomic_script_preserves_ddl_trigger_and_quoted_semicolon(settings, wrapper):
    tools = SQLiteTools(settings.data_dir, settings.data_dir / "databases", 2, 100)
    tools.create_database("review.db")
    script = """
        CREATE TABLE notes(id INTEGER, text TEXT);
        CREATE TABLE history(text TEXT);
        CREATE TRIGGER note_added AFTER INSERT ON notes BEGIN
           INSERT INTO history VALUES (new.text);
        END;
        INSERT INTO notes VALUES (1, 'text; -- literal');
    """
    if wrapper:
        script = "-- wrapper\nBEGIN IMMEDIATE TRANSACTION;\n" + script + "COMMIT; -- done"
    result = tools.execute_sql_script("review.db", script)
    assert result["status"] == "executed"
    assert tools.execute_sql("review.db", "SELECT text FROM history")["rows"] == [
        ["text; -- literal"]
    ]


@pytest.mark.parametrize(
    "script",
    [
        "CREATE TABLE notes(id INTEGER); INSERT INTO missing VALUES (1);",
        "BEGIN; CREATE TABLE notes(id INTEGER); COMMIT; SELECT * FROM missing;",
        "CREATE TABLE notes(id INTEGER); END; SELECT * FROM missing;",
    ],
)
def test_atomic_script_rejects_partial_commit_and_rolls_back_schema(settings, script):
    tools = SQLiteTools(settings.data_dir, settings.data_dir / "databases", 2, 100)
    tools.create_database("review.db")
    with pytest.raises(BotError):
        tools.execute_sql_script("review.db", script)
    assert (
        tools.execute_sql("review.db", "SELECT name FROM sqlite_schema WHERE name='notes'")["rows"]
        == []
    )


def test_factual_fallback_avoids_raw_sensitive_data_and_failed_command():
    turn = TurnResponse()
    turn.observe(
        response("write_file", {"path": "private.txt", "written_bytes": 8, "content": "secret"})
    )
    turn.observe(
        response("run_command", {"exit_code": 2, "stdout": "sensitive output", "timed_out": False})
    )
    with pytest.raises(BotError) as exc:
        turn.render()
    message = str(exc.value)
    assert "8 байтів" in message and "Код завершення: 2" in message
    assert "secret" not in message and "sensitive output" not in message


async def test_confirmed_receipt_retry_is_idempotent(store, monkeypatch):
    original = store.audit_async
    monkeypatch.setattr(
        store, "audit_async", AsyncMock(side_effect=sqlite3.OperationalError("busy"))
    )
    assert not await store.audit_confirmed_delivery(1, "attachment.sent", 1, 123)
    monkeypatch.setattr(store, "audit_async", original)
    await store.retry_confirmed_audits()
    assert not store.pending_confirmed_audits
    assert await store.audit_confirmed_delivery(1, "attachment.sent", 1, 123)
    assert (
        store.connection.execute(
            "SELECT count(*) FROM audit WHERE action='attachment.sent' AND details='1:123'"
        ).fetchone()[0]
        == 1
    )


def test_factual_summary_preserves_report_pending_warning():
    turn = TurnResponse()
    turn.observe(
        response(
            "create_extension",
            {
                "status": "active",
                "manifest": {"id": "example", "version": 1},
                "team_run_id": "a" * 32,
                "report_pending": True,
            },
        )
    )
    result = turn.render()
    assert "Створено example v1" in result and "звіт очікує" in result


async def test_cancelled_activation_report_write_leaves_confirmed_state_visible(
    settings, monkeypatch
):
    history = BuildReports(settings)
    build_id = "b" * 32
    manifest = Manifest(
        id="example", kind="tool", version=1, description="test", example_usage="test"
    )
    source = "# synthetic test"
    candidate = {"source": source, "manifest": manifest.model_dump()}
    await history.save(
        {
            "id": build_id,
            "extension_id": manifest.id,
            "user_id": 1,
            "status": "approved",
            "stage": "completed",
            "candidate": candidate,
        }
    )
    record = ExtensionRecord(manifest=manifest, digest=hashlib.sha256(source.encode()).hexdigest())
    registry = SimpleNamespace(install=AsyncMock(return_value=record), records=lambda: [record])
    original = history.save
    monkeypatch.setattr(history, "save", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await BuildActivation(registry, history).activate(
            {"team_run_id": build_id, "candidate": candidate, "tests": ""},
            manifest,
            1,
            ProgressReporter(),
        )
    assert history.report(build_id, 1)["status"] == "active"
    monkeypatch.setattr(history, "save", original)
    await history.retry_pending_activations()
    assert BuildReports(settings).report(build_id, 1)["status"] == "active"
    registry.install.assert_awaited_once()
