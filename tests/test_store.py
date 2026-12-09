import sqlite3

import pytest
from pydantic import ValidationError

from t_bot.config import Settings
from t_bot.errors import BotError


def test_config_requires_explicit_access(settings):
    settings.require_telegram()
    with pytest.raises(BotError):
        settings.authorize(99)
    with pytest.raises(BotError):
        Settings(_env_file=None).require_telegram()
    with pytest.raises(ValidationError):
        Settings(_env_file=None, allowed_user_ids={-1})


def test_duplicate_update_and_recovery_are_durable(store):
    assert store.enqueue(100, 1, 5, "first")
    assert not store.enqueue(100, 1, 5, "duplicate")
    store.recover()
    assert store.job(100)["status"] == "interrupted"
    assert len(store.pending_messages()) == 1
    store.recover()
    assert len(store.pending_messages()) == 1
    assert not store.claim_update(100)


def test_jobs_and_settings_survive_reopen(store):
    from t_bot.store import Store

    store.set("model:child", "qwen3-coder:30b")
    store.enqueue(100, 1, 5, "one")
    store.enqueue(101, 2, 5, "two")
    reopened = Store(store.path)
    try:
        assert reopened.get("model:child") == "qwen3-coder:30b"
        assert [j["id"] for j in reopened.jobs(1, 5)] == [100]
        assert reopened.jobs(1, 6) == []
    finally:
        reopened.close()


def test_nested_transaction_is_atomic(store):
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.set("first", 1)
            store.notify(5, "must roll back")
            raise RuntimeError("crash")
    assert store.get("first") is None
    assert store.pending_messages() == []


@pytest.mark.parametrize("value", [None, "", "   ", "[]"])
def test_empty_allowed_users_rejects_access_until_explicitly_enabled(value, monkeypatch):
    monkeypatch.delenv("ALLOW_OPEN_ACCESS", raising=False)
    if value is None:
        monkeypatch.delenv("ALLOWED_USER_IDS", raising=False)
    else:
        monkeypatch.setenv("ALLOWED_USER_IDS", value)
    settings = Settings(_env_file=None, telegram_bot_token="123:test")
    assert settings.allowed_user_ids == set()
    assert not settings.allows(99)
    with pytest.raises(BotError, match="ALLOWED_USER_IDS"):
        settings.require_telegram()
    with pytest.raises(BotError):
        settings.authorize(99)

    monkeypatch.setenv("ALLOW_OPEN_ACCESS", "true")
    open_settings = Settings(_env_file=None, telegram_bot_token="123:test")
    open_settings.require_telegram()
    open_settings.authorize(99)


def test_nonempty_allowed_users_environment_still_restricts_access(monkeypatch):
    monkeypatch.setenv("ALLOWED_USER_IDS", "[1, 2]")
    monkeypatch.setenv("ALLOW_OPEN_ACCESS", "true")
    settings = Settings(_env_file=None)
    settings.authorize(2)
    with pytest.raises(BotError):
        settings.authorize(99)


@pytest.mark.parametrize("value", ["", "   ", "[]"])
def test_empty_dependencies_environment_is_unrestricted(value, monkeypatch):
    monkeypatch.setenv("ALLOWED_DEPENDENCIES", value)
    assert Settings(_env_file=None).allowed_dependencies == set()


def test_unset_dependencies_is_unrestricted(monkeypatch):
    monkeypatch.delenv("ALLOWED_DEPENDENCIES", raising=False)
    assert Settings(_env_file=None).allowed_dependencies == set()


def test_dependencies_from_dotenv_and_explicit_list(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOWED_DEPENDENCIES", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("ALLOWED_DEPENDENCIES =\n")
    assert Settings(_env_file=dotenv).allowed_dependencies == set()
    dotenv.write_text('ALLOWED_DEPENDENCIES=["six==1.17.0"]\n')
    assert Settings(_env_file=dotenv).allowed_dependencies == {"six==1.17.0"}


def test_migrate_legacy_outbox_without_losing_pending_records(tmp_path):
    from t_bot.store import Store

    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL,
                text TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO outbox(chat_id,text,sent) VALUES (1,'sent',1),(2,'pending',0);
        """)
    state = Store(path)
    try:
        assert state.pending_messages() == [
            {
                "id": 2,
                "chat_id": 2,
                "text": "pending",
                "sent": 0,
                "next_part": 0,
                "delivery_error": None,
            }
        ]
    finally:
        state.close()


def test_failed_sqlite_commit_rolls_back_before_later_writes(store):
    with store.transaction() as db:
        db.execute("CREATE TABLE parent(id INTEGER PRIMARY KEY)")
        db.execute(
            "CREATE TABLE child(parent INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)"
        )

    with pytest.raises(sqlite3.IntegrityError):
        with store.transaction() as db:
            db.execute("INSERT INTO child VALUES (1)")
            store.notify(5, "must roll back even if only commit fails")

    assert not store.connection.in_transaction
    assert store.pending_messages() == []
    store.notify(5, "next transaction")
    assert store.pending_messages()[0]["text"] == "next transaction"


def test_job_claim_marks_running_and_enqueues_exactly_one_start_notice(store):
    assert store.enqueue(100, 1, 5, "job")
    assert store.begin_job(100)["status"] == "running"
    assert store.begin_job(100) is None
    assert store.begin_job(999) is None
    assert [row["text"] for row in store.pending_messages()] == ["Виконую задачу 100…"]
