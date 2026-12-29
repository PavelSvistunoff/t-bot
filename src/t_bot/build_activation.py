"""Publish approved builds and reconcile cancellation with the active registry."""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING, Protocol

from t_bot.build_reports import BuildReports
from t_bot.development_progress import PIPELINE_STAGES, DevelopmentEvent, ProgressReporter
from t_bot.errors import BotError
from t_bot.extension_team import TeamFailure
from t_bot.manifest import Manifest

if TYPE_CHECKING:
    from t_bot.extensions import ExtensionRecord


class ExtensionRegistry(Protocol):
    async def install(
        self,
        manifest: Manifest,
        source: str,
        user_id: int,
        *,
        tests: str = "",
        build_id: str | None = None,
    ) -> ExtensionRecord: ...

    def records(self) -> list[ExtensionRecord]: ...


class BuildActivation:
    def __init__(self, registry: ExtensionRegistry, history: BuildReports) -> None:
        self.registry = registry
        self.history = history

    async def activate(
        self, build: dict, candidate: Manifest, user_id: int, reporter: ProgressReporter
    ) -> ExtensionRecord:
        """Install the approved candidate and record the outcome on the same build."""
        build_id = build["team_run_id"]
        generated = build["candidate"]
        # Capture the existing report before publication, while failure is still harmless.
        report = self.history.report(build_id, user_id)
        report["pipeline_stage"] = 7
        report.setdefault("events", []).append(
            {"stage": "PipelineStage", "data": {"number": 7, "name": PIPELINE_STAGES[7]}}
        )
        reporter.emit(DevelopmentEvent("activation", "started", build_id))
        try:
            record = await reporter.wait(
                self.registry.install(
                    candidate, generated["source"], user_id, tests=build["tests"], build_id=build_id
                ),
                DevelopmentEvent("activation", "running", build_id),
            )
        except asyncio.CancelledError:
            digest = hashlib.sha256(generated["source"].encode()).hexdigest()
            published = next(
                (
                    item
                    for item in self.registry.records()
                    if item.build_id == build_id
                    and item.manifest == candidate
                    and item.digest == digest
                ),
                None,
            )
            if published is not None:
                await self._record_activation(report, published, generated, reporter)
            else:
                report.update(status="cancelled", stage="activation", error="Активацію скасовано.")
                await self.history.save(report)
                reporter.emit(DevelopmentEvent("activation", "cancelled", build_id))
            raise
        except (BotError, ValueError, OSError) as exc:
            report.update(status="failed", stage="activation", error=str(exc)[-2000:])
            await self.history.save(report)
            reporter.emit(DevelopmentEvent("activation", "failed", build_id))
            raise TeamFailure(report) from exc
        if not await self._record_activation(report, record, generated, reporter):
            build["report_pending"] = True
        return record

    async def _record_activation(
        self, report: dict, record: ExtensionRecord, generated: dict, reporter: ProgressReporter
    ) -> bool:
        build_id = report["id"]
        report.update(
            status="active",
            stage="completed",
            candidate={**generated, "manifest": record.manifest.model_dump()},
        )
        saved = await self.history.save_activation(report)
        detail = f"Активовано {record.manifest.id}."
        if not saved:
            detail += " Збереження звіту очікує повторної спроби."
        reporter.emit(DevelopmentEvent("activation", "completed", build_id, detail=detail))
        return saved
