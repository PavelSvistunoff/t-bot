"""Durable operations and an outbox; accepted updates are never executed twice."""

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, TypedDict, cast

_SQLITE_RETRY_DELAYS_SECONDS = (0.05, 0.15)
logger = logging.getLogger(__name__)


def is_sqlite_locked(error: sqlite3.OperationalError) -> bool:
    primary_code = getattr(error, "sqlite_errorcode", 0) & 0xFF
    return primary_code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}


class JobRow(TypedDict):
    id: int
    user_id: int
    chat_id: int
    text: str
    status: str
    result: str | None
    created: float


class Store:
    def __init__(self, path: Path):
        self.path = path
        self.connection = sqlite3.connect(path, timeout=10)
        self.connection.row_factory = sqlite3.Row
        self.transaction_depth = 0
        self.pending_confirmed_audits: dict[tuple[int, str, str], None] = {}
        self.confirmed_audit_lock = asyncio.Lock()
        self.connection.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
                text TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
                result TEXT, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS updates(id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS outbox(
                id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL,
                text TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0,
                next_part INTEGER NOT NULL DEFAULT 0, delivery_error TEXT);
            CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY, created REAL NOT NULL, user_id INTEGER NOT NULL,
                action TEXT NOT NULL, details TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS extensions(
                id TEXT PRIMARY KEY, manifest TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 0, deleted INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS extension_edits(
                id TEXT PRIMARY KEY, source BLOB, manifest BLOB, tests BLOB, specification BLOB);
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_extension
                ON extensions(id) WHERE active=1;
        """)
        with self.transaction() as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(extension_edits)")}
            if "specification" not in columns:
                db.execute("ALTER TABLE extension_edits ADD COLUMN specification BLOB")
        self._migrate_outbox()
        self.connection.executescript("""
            CREATE INDEX IF NOT EXISTS outbox_pending
                ON outbox(id) WHERE sent=0 AND delivery_error IS NULL;
            CREATE INDEX IF NOT EXISTS outbox_chat_pending
                ON outbox(chat_id,id) WHERE sent=0 AND delivery_error IS NULL;
            CREATE INDEX IF NOT EXISTS jobs_by_conversation
                ON jobs(user_id, chat_id, id DESC);
        """)

        # Runtime writers retry asynchronously. Synchronous callbacks must never wait on locks.
        self.connection.execute("PRAGMA busy_timeout=0")

    def _migrate_outbox(self) -> None:
        with self.transaction() as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(outbox)")}
            if "next_part" not in columns:
                db.execute("ALTER TABLE outbox ADD COLUMN next_part INTEGER NOT NULL DEFAULT 0")
            if "delivery_error" not in columns:
                db.execute("ALTER TABLE outbox ADD COLUMN delivery_error TEXT")

            if "retry_count" not in columns:
                db.execute("ALTER TABLE outbox ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")
            if "next_attempt_at" not in columns:
                db.execute("ALTER TABLE outbox ADD COLUMN next_attempt_at REAL NOT NULL DEFAULT 0")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        depth = self.transaction_depth
        savepoint = f"nested_{depth}"
        self.connection.execute(f"SAVEPOINT {savepoint}" if depth else "BEGIN IMMEDIATE")
        self.transaction_depth += 1
        try:
            yield self.connection
            if depth:
                self.connection.execute(f"RELEASE {savepoint}")
            else:
                self.connection.commit()
        except BaseException as error:
            try:
                if self.connection.in_transaction:
                    if depth:
                        self.connection.execute(f"ROLLBACK TO {savepoint}")
                        self.connection.execute(f"RELEASE {savepoint}")
                    else:
                        self.connection.rollback()
            except sqlite3.Error as rollback_error:
                error.add_note(f"SQLite rollback also failed: {type(rollback_error).__name__}")
            raise
        finally:
            self.transaction_depth -= 1

    async def retry_write[T](self, write: Callable[[], T]) -> T:
        """Try a short, synchronous write; wait asynchronously only for lock contention."""
        for delay in _SQLITE_RETRY_DELAYS_SECONDS:
            try:
                return write()
            except sqlite3.OperationalError as exc:
                if not is_sqlite_locked(exc):
                    raise
                await asyncio.sleep(delay)
        return write()

    def close(self) -> None:
        self.connection.close()

    def get(self, key: str, default: Any = None) -> Any:
        row = self.connection.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key: str, value: Any) -> None:
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))

    async def write_transaction[T](self, operation: Callable[[sqlite3.Connection], T]) -> T:
        """Retry a synchronous database operation only after rolling back the whole attempt."""

        def commit() -> T:
            with self.transaction() as db:
                return operation(db)

        return await self.retry_write(commit)

    async def change_model(self, user_id: int, agent_id: str, model: str) -> None:
        def commit(_: sqlite3.Connection) -> None:
            self.set("model:" + agent_id, model)
            self.audit(user_id, "model", f"{agent_id}:{model}")

        await self.write_transaction(commit)

    async def audit_async(
        self, user_id: int, action: str, details: str, *, once: bool = False
    ) -> None:
        operation = self.audit_once if once else self.audit
        await self.retry_write(lambda: operation(user_id, action, details))

    async def audit_confirmed_delivery(
        self, user_id: int, action: str, chat_id: int, message_id: int
    ) -> bool:
        """Persist only the audit receipt after Telegram has confirmed delivery."""
        receipt = (user_id, action, f"{chat_id}:{message_id}")
        self.pending_confirmed_audits[receipt] = None
        return await self._persist_confirmed_audit(receipt)

    async def _persist_confirmed_audit(
        self, receipt: tuple[int, str, str], *, log_failure: bool = True
    ) -> bool:
        async with self.confirmed_audit_lock:
            if receipt not in self.pending_confirmed_audits:
                return True
            try:
                await self.audit_async(*receipt, once=True)
            except (sqlite3.Error, OSError) as exc:
                if log_failure:
                    logger.warning(
                        "telegram.confirmed_audit_pending", extra={"error_type": type(exc).__name__}
                    )
                return False
            self.pending_confirmed_audits.pop(receipt, None)
            return True

    async def retry_confirmed_audits(self) -> None:
        # Never replay any Telegram API operation to repair an audit record.
        for receipt in tuple(self.pending_confirmed_audits):
            if not await self._persist_confirmed_audit(receipt, log_failure=False):
                break

    def claim_update(self, update_id: int) -> bool:
        with self.transaction() as db:
            return (
                db.execute("INSERT OR IGNORE INTO updates VALUES (?)", (update_id,)).rowcount == 1
            )

    def has_update(self, update_id: int) -> bool:
        row = self.connection.execute("SELECT 1 FROM updates WHERE id=?", (update_id,)).fetchone()
        return row is not None

    def enqueue(self, update_id: int, user_id: int, chat_id: int, text: str) -> bool:
        with self.transaction() as db:
            if not db.execute("INSERT OR IGNORE INTO updates VALUES (?)", (update_id,)).rowcount:
                return False
            db.execute(
                "INSERT INTO jobs(id,user_id,chat_id,text,created) VALUES (?,?,?,?,?)",
                (update_id, user_id, chat_id, text, time.time()),
            )
        return True

    def job(self, job_id: int) -> JobRow:
        row = self.connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return cast(JobRow, dict(row))

    def jobs(self, user_id: int, chat_id: int) -> list[dict]:
        rows = self.connection.execute(
            "SELECT id,status,result FROM jobs WHERE user_id=? AND chat_id=? "
            "ORDER BY id DESC LIMIT 10",
            (user_id, chat_id),
        )
        return [dict(row) for row in rows]

    def has_pending_jobs(self, user_id: int, chat_id: int) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM jobs WHERE user_id=? AND chat_id=? "
                "AND status IN ('queued','running') LIMIT 1",
                (user_id, chat_id),
            ).fetchone()
            is not None
        )

    def begin_job(self, job_id: int) -> JobRow | None:
        """Claim one queued job and add its start notice in the same transaction."""
        with self.transaction() as db:
            row = db.execute(
                "UPDATE jobs SET status='running' WHERE id=? AND status='queued' RETURNING *",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "INSERT INTO outbox(chat_id,text) VALUES (?,?)",
                (row["chat_id"], f"Виконую задачу {job_id}…"),
            )
            return cast(JobRow, dict(row))

    def finish(self, job_id: int, status: str, result: str) -> bool:
        with self.transaction() as db:
            row = db.execute(
                "UPDATE jobs SET status=?,result=? WHERE id=? AND status IN ('queued','running') "
                "RETURNING chat_id",
                (status, result, job_id),
            ).fetchone()
            if row is None:
                return False
            db.execute("INSERT INTO outbox(chat_id,text) VALUES (?,?)", (row[0], result))
            return True

    def recover(self) -> None:
        """Atomically interrupt unfinished jobs without executing provider calls again."""
        with self.transaction() as db:
            rows = db.execute(
                "UPDATE jobs SET status='interrupted', "
                "result=CASE status "
                "WHEN 'queued' THEN 'Задачу ' || id || ' перервано до початку виконання.' "
                "ELSE 'Задачу ' || id || ' перервано під час виконання. "
                "Дії могли вже відбутися; перевірте стан перед повтором.' END "
                "WHERE status IN ('queued','running') RETURNING chat_id,result"
            ).fetchall()
            db.executemany("INSERT INTO outbox(chat_id,text) VALUES (?,?)", rows)

    def notify(self, chat_id: int, text: str) -> None:
        with self.transaction() as db:
            db.execute("INSERT INTO outbox(chat_id,text) VALUES (?,?)", (chat_id, text))

    def pending_messages(self) -> list[dict]:
        return [
            dict(row)
            for row in self.connection.execute(
                "SELECT * FROM outbox WHERE sent=0 AND delivery_error IS NULL ORDER BY id LIMIT 20"
            )
        ]

    def ready_messages(self, now: float) -> list[dict]:
        """Exclude a delayed message and all later messages in its chat before LIMIT."""
        rows = self.connection.execute(
            """
            SELECT m.* FROM outbox m WHERE m.sent=0 AND m.delivery_error IS NULL
            AND NOT EXISTS (
                SELECT 1 FROM outbox earlier WHERE earlier.chat_id=m.chat_id
                AND earlier.sent=0 AND earlier.delivery_error IS NULL
                AND earlier.id<=m.id AND earlier.next_attempt_at>?
            ) ORDER BY m.id LIMIT 20
        """,
            (now,),
        )
        return [dict(row) for row in rows]

    def delay_message(self, message_id: int, deadline: float) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE outbox SET retry_count=retry_count+1,next_attempt_at=? WHERE id=?",
                (deadline, message_id),
            )

    def record_outbox_progress(self, message_id: int, next_part: int, *, complete: bool) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE outbox SET next_part=?, sent=?, retry_count=0, next_attempt_at=0 "
                "WHERE id=?",
                (next_part, int(complete), message_id),
            )

    def mark_outbox_failed(self, message_id: int, error_type: str) -> None:
        with self.transaction() as db:
            db.execute("UPDATE outbox SET delivery_error=? WHERE id=?", (error_type, message_id))

    def audit(self, user_id: int, action: str, details: str) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO audit(created,user_id,action,details) VALUES (?,?,?,?)",
                (time.time(), user_id, action, details),
            )

    def audit_once(self, user_id: int, action: str, details: str) -> None:
        """Insert one audit receipt for the same confirmed operation."""
        with self.transaction() as db:
            db.execute(
                "INSERT INTO audit(created,user_id,action,details) SELECT ?,?,?,? "
                "WHERE NOT EXISTS (SELECT 1 FROM audit WHERE user_id=? AND action=? AND details=?)",
                (time.time(), user_id, action, details, user_id, action, details),
            )

    def backup(self, destination: Path) -> None:
        with closing(sqlite3.connect(destination)) as target:
            self.connection.backup(target)
