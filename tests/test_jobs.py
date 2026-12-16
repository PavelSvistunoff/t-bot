import asyncio
import sqlite3

import pytest

from t_bot.errors import BotError
from t_bot.jobs import Jobs


class RecordingRuntime:
    def __init__(self):
        self.started = []
        self.release = asyncio.Event()

    async def run(self, user_id, chat_id, job_id, text):
        self.started.append(job_id)
        await self.release.wait()
        return text.upper()


async def test_order_dedup_and_cancel(settings, store):
    runtime = RecordingRuntime()
    jobs = Jobs(settings, store, runtime)
    jobs.start()
    try:
        assert jobs.submit(100, 1, 5, "one")
        assert not jobs.submit(100, 1, 5, "duplicate")
        jobs.submit(101, 1, 5, "two")
        for _ in range(100):
            if runtime.started:
                break
            await asyncio.sleep(0.001)
        assert runtime.started == [100]
        with pytest.raises(BotError):
            jobs.cancel(100, 99, 5)
        jobs.cancel(100, 1, 5)
        runtime.release.set()
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert store.job(100)["status"] == "cancelled"
        assert store.job(101)["result"] == "TWO"
    finally:
        runtime.release.set()
        await jobs.shutdown()


async def test_shutdown_recovers_queued_jobs(settings, store):
    settings.shutdown_timeout_seconds = 1
    runtime = RecordingRuntime()
    jobs = Jobs(settings, store, runtime)
    jobs.start()
    jobs.submit(100, 1, 5, "one")
    jobs.submit(101, 1, 5, "two")
    await jobs.shutdown()
    assert store.job(100)["status"] == "interrupted"
    assert store.job(101)["status"] == "interrupted"


async def test_cancel_is_not_overwritten_by_a_late_provider_result(settings, store):
    entered = asyncio.Event()

    class LateRuntime:
        async def run(self, user_id, chat_id, job_id, text):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "late result"

    jobs = Jobs(settings, store, LateRuntime())
    jobs.start()
    try:
        jobs.submit(100, 1, 5, "first")
        await asyncio.wait_for(entered.wait(), 2)
        jobs.cancel(100, 1, 5)
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert store.job(100)["status"] == "cancelled"
        assert "late result" not in [m["text"] for m in store.pending_messages()]
    finally:
        await jobs.shutdown()


async def test_busy_conversation_does_not_block_another_conversation(settings, store):
    first_started, other_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    started = []

    class Runtime:
        async def run(self, user_id, chat_id, job_id, text):
            started.append(job_id)
            if job_id == 100:
                first_started.set()
                await release.wait()
            if job_id == 102:
                other_started.set()
            return text

    settings.max_parallel_tasks = 2
    jobs = Jobs(settings, store, Runtime())
    jobs.start()
    try:
        jobs.submit(100, 1, 5, "first")
        await asyncio.wait_for(first_started.wait(), 2)
        jobs.submit(101, 1, 5, "same conversation")
        jobs.submit(102, 1, 6, "another conversation")
        await asyncio.wait_for(other_started.wait(), 2)
        assert started == [100, 102]
        release.set()
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert started == [100, 102, 101]
    finally:
        release.set()
        await jobs.shutdown()


async def test_cancelling_a_queued_job_releases_capacity_immediately(settings, store):
    settings.queue_size = 1
    jobs = Jobs(settings, store, RecordingRuntime())
    assert jobs.submit(100, 1, 5, "first")
    assert not jobs.submit(100, 1, 5, "Telegram retry")
    assert jobs.queue.full()
    jobs.cancel(100, 1, 5)
    assert jobs.queue.empty()
    assert jobs.submit(101, 1, 5, "second")
    assert store.job(100)["status"] == "cancelled"


async def test_worker_retries_transient_claim_and_keeps_processing(settings, store, monkeypatch):
    runtime = RecordingRuntime()
    runtime.release.set()
    real_claim = store.begin_job
    attempts = []

    def claim(job_id):
        attempts.append(job_id)
        if len(attempts) == 1:
            error = sqlite3.OperationalError("temporarily busy")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return real_claim(job_id)

    monkeypatch.setattr(store, "begin_job", claim)
    settings.max_parallel_tasks = 1
    jobs = Jobs(settings, store, runtime)
    jobs.start()
    try:
        jobs.submit(100, 1, 5, "test")
        jobs.submit(101, 1, 5, "next")
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert attempts == [100, 100, 101]
        assert runtime.started == [100, 101]
        assert store.job(100)["status"] == "done"
        assert store.job(101)["status"] == "done"
    finally:
        await jobs.shutdown()


@pytest.mark.parametrize(
    ("sqlite_code", "failed_writes", "expected_attempts", "expected_status"),
    [
        (sqlite3.SQLITE_BUSY_SNAPSHOT, 1, 2, "done"),
        (sqlite3.SQLITE_LOCKED, 5, 3, "interrupted"),
        (sqlite3.SQLITE_FULL, 5, 1, "interrupted"),
    ],
    ids=["transient-lock-recovers-result", "retry-budget-exhausted", "disk-full-is-not-retried"],
)
async def test_completion_storage_errors_never_rerun_provider(
    settings, store, monkeypatch, sqlite_code, failed_writes, expected_attempts, expected_status
):
    runtime = RecordingRuntime()
    runtime.release.set()
    jobs = Jobs(settings, store, runtime)
    original_finish = store.finish
    writes = 0

    def finish(job_id, status, result):
        nonlocal writes
        if status == "done":
            writes += 1
            if writes <= failed_writes:
                error = sqlite3.OperationalError("storage unavailable")
                error.sqlite_errorcode = sqlite_code
                raise error
        return original_finish(job_id, status, result)

    monkeypatch.setattr(store, "finish", finish)
    jobs.start()
    try:
        jobs.submit(100, 1, 5, "computed result")
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert writes == expected_attempts
        assert runtime.started == [100]
        job = store.job(100)
        assert job["status"] == expected_status
        messages = [message["text"] for message in store.pending_messages()]
        if expected_status == "done":
            assert job["result"] == "COMPUTED RESULT"
            assert messages.count("COMPUTED RESULT") == 1
        else:
            assert "помилку сховища" in job["result"]
            assert "COMPUTED RESULT" not in messages
            assert not any("Помилка моделі" in message for message in messages)
    finally:
        await jobs.shutdown()


async def test_cancel_while_waiting_to_save_result_does_not_publish_it(
    settings, store, monkeypatch
):
    runtime = RecordingRuntime()
    runtime.release.set()
    jobs = Jobs(settings, store, runtime)
    first_write = asyncio.Event()
    original_finish = store.finish

    def finish(job_id, status, result):
        if status == "done":
            first_write.set()
            error = sqlite3.OperationalError("temporarily busy")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return original_finish(job_id, status, result)

    monkeypatch.setattr(store, "finish", finish)
    jobs.start()
    try:
        jobs.submit(100, 1, 5, "should not publish")
        await asyncio.wait_for(first_write.wait(), 2)
        assert jobs.cancel(100, 1, 5) == "Скасування запитано."
        await asyncio.wait_for(jobs.queue.join(), 2)
        assert store.job(100)["status"] == "cancelled"
        assert runtime.started == [100]
        assert "SHOULD NOT PUBLISH" not in [message["text"] for message in store.pending_messages()]
    finally:
        await jobs.shutdown()
