"""Durable team build reports, ownership checks and restart recovery."""

import asyncio
import copy
import hashlib
import json
import logging
import os
import stat
import tempfile
from pathlib import Path

from t_bot.blocking_io import run_sync_operation
from t_bot.config import Settings
from t_bot.errors import BotError

logger = logging.getLogger(__name__)


class BuildReports:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.directory = settings.data_dir / "team_runs"

    async def save(self, report: dict) -> None:
        snapshot = copy.deepcopy(report)

        def write() -> None:
            directory = self.directory / snapshot["id"]
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor, path = tempfile.mkstemp(prefix=".report-", suffix=".tmp", dir=directory)
            temporary = Path(path)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(snapshot, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, directory / "report.json")
            finally:
                temporary.unlink(missing_ok=True)

        await run_sync_operation(write)

    @staticmethod
    def _load(path: Path) -> dict:
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Report is not a regular file")
                report = json.load(stream)
            required = {"id", "status", "stage", "extension_id"}
            if (
                not isinstance(report, dict)
                or any(not isinstance(report.get(field), str) for field in required)
                or type(report.get("user_id")) is not int
            ):
                raise ValueError("Invalid report fields")
            if report["id"] != path.parent.name:
                raise ValueError("Report ID differs from directory")
            return report
        except (OSError, ValueError) as exc:
            raise BotError("Збережений звіт конвеєра пошкоджений або недоступний.") from exc

    def reports(self, user_id: int) -> list[dict]:
        self.settings.authorize(user_id)
        if not self.directory.exists():
            return []
        reports = []
        candidates = []
        for path in self.directory.glob("*/report.json"):
            try:
                candidates.append((path.stat().st_mtime_ns, path))
            except OSError:
                logger.warning("team_report.unreadable")
        for _, path in sorted(candidates, reverse=True):
            try:
                data = self._load(path)
            except BotError:
                logger.warning("team_report.unreadable")
                continue
            if data["user_id"] == user_id:
                reports.append(
                    {k: data.get(k) for k in ("id", "extension_id", "status", "stage", "error")}
                )
                if len(reports) == 20:
                    break
        return reports

    def report(self, build_id: str, user_id: int) -> dict:
        self.settings.authorize(user_id)
        if len(build_id) != 32 or any(c not in "0123456789abcdef" for c in build_id):
            raise BotError("Некоректний ID конвеєра.")
        path = self.directory / build_id / "report.json"
        if not path.is_file():
            raise BotError("Конвеєр не знайдено.")
        report = self._load(path)
        if report["user_id"] != user_id:
            raise BotError("Доступ до конвеєра заборонено.")
        return report

    async def recover(self, active_extensions: dict[tuple[str, int], str] | None = None) -> None:
        if not await asyncio.to_thread(self.directory.exists):
            return
        for path in await asyncio.to_thread(lambda: list(self.directory.glob("*/report.json"))):
            try:
                report = await asyncio.to_thread(self._load, path)
            except BotError:
                logger.warning("team_report.unreadable")
                continue
            if report["status"] in {"running", "approved"}:
                candidate = report.get("candidate")
                manifest = candidate.get("manifest") if isinstance(candidate, dict) else None
                source = candidate.get("source") if isinstance(candidate, dict) else None
                if isinstance(manifest, dict) and isinstance(source, str):
                    name, version = manifest.get("id"), manifest.get("version")
                    if isinstance(name, str) and type(version) is int:
                        key = (name, version)
                        digest = hashlib.sha256(source.encode()).hexdigest()
                        if (active_extensions or {}).get(key) == digest:
                            report.update(status="active", stage="completed", version=version)
                            await self.save(report)
                            continue
                report.update(
                    status="interrupted", error="Процес бота завершився під час конвеєра."
                )
                await self.save(report)
