"""Authorized administrative tools exposed only to the root ADK agent."""

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from t_bot.config import Settings
from t_bot.control import RestartControl
from t_bot.development_progress import DevelopmentEvent, progress_text
from t_bot.errors import BotError
from t_bot.extension_team import TeamFailure
from t_bot.extensions import Extensions
from t_bot.ollama import Ollama
from t_bot.spec_approval import SpecApprovals, pause_deadline
from t_bot.store import Store
from t_bot.tool_names import BASIC_TOOL_DESCRIPTIONS

if TYPE_CHECKING:
    from t_bot.runtime import Invocation


class AdminTools:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        ollama: Ollama,
        extensions: Extensions,
        restart: RestartControl,
        authorize: Callable[[], "Invocation"],
    ):
        self.settings = settings
        self.store = store
        self.ollama = ollama
        self.extensions = extensions
        self.restart = restart
        self.authorize_tool = authorize
        self.approvals: SpecApprovals | None = None

    @property
    def functions(self) -> list[Callable]:
        return [
            self.list_resources,
            self.restart_bot,
            self.set_model,
            self.create_extension,
            self.update_extension,
            self.manage_extension,
        ]

    async def list_resources(self, resource: str = "all") -> dict:
        """List all/models/jobs/extensions/tools/builds, plus current model and restart status."""
        invocation = self.authorize_tool()
        result: dict = {}
        if resource in {"all", "models"}:
            result["models"] = await self.ollama.models()
        if resource in {"all", "jobs"}:
            result["jobs"] = self.store.jobs(invocation.user_id, invocation.chat_id)
        if resource == "builds":
            result["builds"] = await asyncio.to_thread(
                self.extensions.team.reports, invocation.user_id
            )
        if resource in {"all", "extensions", "tools"}:
            result["extensions"] = [r.manifest.model_dump() for r in self.extensions.records()]
            result["builtin_tools"] = BASIC_TOOL_DESCRIPTIONS
            result["filesystem_root"] = str(self.settings.filesystem_root)
        result["default_model"] = self.store.get("model:root", self.settings.default_model)
        result["restart_pending"] = self.restart.requested
        return result

    async def restart_bot(self, reason: str) -> dict:
        """Restart this bot through its supervisor, preserving sessions. State the reason."""
        invocation = self.authorize_tool()
        try:
            return {
                "result": await self.store.retry_write(
                    lambda: self.restart.request(invocation.user_id, invocation.chat_id, reason)
                )
            }
        except BotError as exc:
            return {"error": str(exc)}

    async def set_model(self, model: str, agent_id: str = "root") -> dict:
        """Set the installed Ollama model for root or an agent, effective next message."""
        invocation = self.authorize_tool()
        try:
            await self.ollama.require_model(model)
            if agent_id != "root":
                if self.extensions.get(agent_id).manifest.kind == "tool":
                    raise BotError("Інструмент не має власної моделі.")
            await self.store.change_model(invocation.user_id, agent_id, model)
            return {"agent": agent_id, "model": model, "effective": "next_message"}
        except BotError as exc:
            return {"error": str(exc)}

    async def create_extension(
        self,
        request: str,
        kind: str,
        extension_id: str,
        parent: str = "root",
        model: str = "",
        dependencies: list[str] | None = None,
        input_from: str = "",
        permissions: list[str] | None = None,
        continue_task: bool = False,
    ) -> dict:
        """Build through PM, Analyst/web research, PM, user approval, Developer, QA and Reviewer.

        Activation requires executed happy/failure tests and Developer code approval.
        Failures return a saved team report instead of activating unverified code.

        kind: tool, agent, subagent. extension_id: unique lowercase Python identifier.
        parent: root or active parent agent ID. model: installed Ollama model or empty for default.
        dependencies: main package names or package==version; pip resolves transitive dependencies.
        Pass the exact approved pins returned by install_dependencies.
        An explicit list is applied by host code; [] forbids added dependencies. If omitted,
        the generator chooses and declares required packages. Installation happens automatically.
        input_from: existing producer tool ID, e.g. word_count; consume its output instead of
        recounting a file. For word_count plots the input is char_frequency, not file_path.
        permissions: for new Python tools, supply only necessary permissions ("workspace",
        "network"). [] disables both persistent workspace and network; omit if not specified.
        Do not grant permissions the user explicitly prohibits.
        For existing extensions prefer update_extension with the exact installed ID.
        Set continue_task only when the user asked to perform the original task now,
        not when the user asked only to create or install the extension.
        """
        return await self._build(
            request,
            extension_id,
            kind=kind,
            parent=parent,
            model=model,
            dependencies=dependencies,
            input_from=input_from,
            permissions=permissions,
            continue_task=continue_task,
        )

    async def update_extension(
        self,
        extension_id: str,
        request: str,
        mode: str = "extend",
        dependencies: list[str] | None = None,
    ) -> dict:
        """Update an active extension in place after specification approval, QA and review.

        Use the exact ID from list_resources("extensions"). Describe the requested changes.
        Use extend for additions or fixes that must pass existing tests. Use rewrite for an
        explicitly requested redesign that can replace old behavior. Omit dependencies to
        keep installed pins, or supply the complete replacement list. Permissions are retained.
        """
        return await self._build(request, extension_id, update_mode=mode, dependencies=dependencies)

    async def _build(
        self,
        request: str,
        extension_id: str,
        *,
        kind: str | None = None,
        parent: str = "root",
        model: str = "",
        dependencies: list[str] | None = None,
        input_from: str = "",
        permissions: list[str] | None = None,
        continue_task: bool = False,
        update_mode: str = "",
    ) -> dict:
        invocation = self.authorize_tool()
        approvals = self.approvals

        async def review_spec(spec: dict) -> dict:
            assert approvals is not None
            with pause_deadline(invocation.deadline):
                return await approvals.review(
                    invocation.user_id,
                    invocation.chat_id,
                    invocation.job_id,
                    extension_id,
                    invocation.original_text or request,
                    spec,
                )

        def notify_progress(event: DevelopmentEvent) -> None:
            self.settings.authorize(invocation.user_id)
            self.store.notify(
                invocation.chat_id, progress_text(event, extension_id, invocation.job_id)
            )

        try:
            if invocation.deadline is not None:
                deadline = asyncio.get_running_loop().time() + (
                    self.settings.extension_team_timeout_seconds
                    + self.settings.model_timeout_seconds
                )
                invocation.deadline.reschedule(
                    max(invocation.deadline.when() or deadline, deadline)
                )
            result = await self.extensions.create(
                request,
                kind,
                extension_id,
                parent,
                model,
                invocation.user_id,
                dependencies=dependencies,
                input_from=input_from,
                permissions=permissions,
                progress=notify_progress,
                review_spec=review_spec if approvals else None,
                permission_request=invocation.original_text,
                update_mode=update_mode,
            )
            result.pop("source", None)
            if continue_task:
                result["continue_task"] = True
            result["source_command"] = f"/source {extension_id}"
            return result
        except TeamFailure as exc:
            return {
                "error": str(exc),
                "status": "not_activated",
                "team_run_id": exc.report["id"],
                "report_command": "/build " + exc.report["id"],
            }
        except (BotError, ValueError) as exc:
            return {"error": str(exc)[:2000], "status": "not_activated"}

    async def manage_extension(
        self,
        extension_id: str,
        action: str,
    ) -> dict:
        """Manage an extension: enable, disable or delete by ID.

        Disable active children before disabling their parent. Changes apply next message.
        """
        invocation = self.authorize_tool()
        try:
            return {
                "result": await self.extensions.manage(
                    extension_id,
                    action,
                    invocation.user_id,
                )
            }
        except BotError as exc:
            return {"error": str(exc)}
