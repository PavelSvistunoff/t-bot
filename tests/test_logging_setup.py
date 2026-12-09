import json
import logging

from t_bot.logging_setup import JsonFormatter


def test_structured_log_uses_record_time_and_ignores_unserializable_extra():
    record = logging.LogRecord("tests", logging.WARNING, "", 0, "operation.failed", (), None)
    record.created = 0
    record.job_id = 42
    record.outbox_id = 100
    record.error_type = "ValueError"
    record.agent_id = object()
    record.secret = "not included"
    assert json.loads(JsonFormatter().format(record)) == {
        "time": "1970-01-01T00:00:00+00:00",
        "level": "WARNING",
        "logger": "tests",
        "event": "operation.failed",
        "job_id": 42,
        "outbox_id": 100,
        "error_type": "ValueError",
    }
