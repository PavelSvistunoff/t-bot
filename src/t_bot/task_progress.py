"""Report observed tool outcomes when the model stops without a user-facing answer."""

from dataclasses import dataclass, field
from datetime import datetime

from google.adk.events import Event

from t_bot.errors import BotError
from t_bot.tool_names import BUILD_TOOLS


def _outcome_error(data: dict) -> object | None:
    if data.get("error"):
        return data["error"]
    if data.get("timed_out"):
        return "Перевищено час виконання інструмента."
    if type(data.get("exit_code")) is int and data["exit_code"] != 0:
        return f"Код завершення: {data['exit_code']}."
    if data.get("status") in ("failed", "cancelled", "interrupted", "not_activated"):
        return "Інструмент не підтвердив успішного завершення."
    if data.get("success") is False or data.get("ok") is False:
        return "Інструмент повідомив про невдачу."
    return None


def _clock_outcome(data: dict) -> str | None:
    try:
        value = datetime.fromisoformat(data["iso8601"])
        if value.tzinfo is not None:
            return "Поточна дата й час: " + value.isoformat(timespec="seconds")
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _safe_outcome(name: str, data: dict) -> str | None:
    """Summarize confirmed responses without echoing arbitrary tool content or secrets."""
    if name == "get_current_datetime":
        return _clock_outcome(data) or (
            "Формат відповіді годинника не підтверджено." if data else None
        )
    if name == "take_screenshot" and data.get("status") == "sent":
        return "Зображення надіслано."
    if name in {"execute_sql", "execute_sql_script"} and type(data.get("affected_rows")) is int:
        return f"{name}: отримано результат; змінено рядків: {data['affected_rows']}."
    if name == "write_file" and type(data.get("written_bytes")) is int:
        return f"Запис файлу підтверджено: {data['written_bytes']} байтів."
    if name == "delete_file" and data.get("status") == "deleted":
        return "Видалення файлу підтверджено."
    if name == "create_directory" and data.get("status") == "directory_ready":
        return "Каталог готовий."
    if name == "run_command" and data.get("exit_code") == 0:
        return "Консольна команда завершилася з кодом 0."
    if data:
        return f"{name}: інструмент повернув результат (без повторного виконання)."
    return None


@dataclass
class TaskProgress:
    outcomes: list[str] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    team_result: dict | None = None

    def observe(self, event: Event) -> None:
        for part in (event.content.parts or []) if event.content else []:
            response = part.function_response
            if response is None:
                continue
            data = response.response or {}
            name = response.name or "інструмент"
            if name in BUILD_TOOLS and data.get("team_run_id"):
                self.team_result = data
            error = _outcome_error(data)
            if error:
                # Show an actionable error, never model thoughts or an entire subprocess traceback.
                lines = str(error).strip().splitlines()
                detail = next(
                    (
                        line
                        for line in reversed(lines)
                        if line.startswith(("ERROR:", "ModuleNotFoundError:"))
                    ),
                    lines[-1] if lines else "Невідома помилка інструмента.",
                )
                self.failures[name] = detail[:600]
                self.outcomes.append(f"{name}: помилка — {detail[:600]}")
                continue
            self.failures.pop(name, None)
            if name in BUILD_TOOLS and data.get("status") == "active":
                self.failures.pop("install_dependencies", None)
                manifest = data.get("manifest", {})
                action = "Оновлено" if data.get("updated") else "Створено"
                self.outcomes.append(f"{action} {manifest.get('id')}; перевірка пройдена.")
            elif name == "install_dependencies" and data.get("status") == "installed":
                self.outcomes.append(
                    "Встановлено бібліотеки: " + ", ".join(data.get("dependencies", []))
                )
            elif name == "send_file" and data.get("status") == "sent":
                self.outcomes.append("Файл надіслано: " + str(data.get("filename", "")))
            elif outcome := _safe_outcome(name, data):
                self.outcomes.append(outcome)
            if data.get("audit_pending"):
                self.outcomes.append("Доставку підтверджено; запис аудиту очікує повторної спроби.")

    def team_summary(self, *, next_message: bool = True) -> str:
        """Produce a factual final answer without another model call after the team finishes."""
        if self.team_result is None:
            raise BotError("Результату команди ще немає.")
        result = self.team_result
        command = result.get("report_command", "/build " + result["team_run_id"])
        if result.get("status") != "active":
            raise BotError(
                "Розширення не активовано. "
                + str(result.get("error", ""))
                + "\nЗбережений звіт: "
                + command
            )
        manifest = result["manifest"]
        action = "Оновлено" if result.get("updated") else "Створено"
        return (
            f"{action} {manifest['id']}. "
            f"QA: {result.get('qa', {}).get('tests_run', 0)} тестів пройдено; "
            "Code reviewer схвалив реалізацію.\n"
            + str(result.get("usage", ""))
            + "\nЗвіт команди: "
            + command
            + (
                "\nАктивацію підтверджено; звіт очікує повторного запису."
                if result.get("report_pending")
                else ""
            )
            + ("\nРозширення доступне з наступного повідомлення." if next_message else "")
        )

    def missing_answer(self) -> str:
        text = "Модель завершила роботу без текстової відповіді (MODEL_RETURNED_NO_CONTENT)."
        if self.outcomes:
            text += "\nФактичні результати:\n" + "\n".join(self.outcomes[-6:])
        else:
            text += "\nПідтверджених результатів інструментів немає."
        text += "\nДії автоматично не повторювалися."
        if self.failures:
            text += " Деякі операції не завершилися; перевірте помилки вище."
            raise BotError(text)
        if not self.outcomes:
            raise BotError(text)
        return text


@dataclass
class TurnResponse:
    """Accumulate a visible answer separately from factual tool outcomes."""

    progress: TaskProgress = field(default_factory=TaskProgress)
    final_parts: list[str] = field(default_factory=list)

    def observe(self, event: Event) -> None:
        self.progress.observe(event)
        if not event.is_final_response() or not event.content:
            return
        parts = [
            part.text
            for part in event.content.parts or []
            if part.text and part.text.strip() and not part.thought
        ]
        if parts:
            self.final_parts = parts

    def render(self) -> str:
        if self.progress.team_result is not None:
            return self.progress.team_summary()
        if self.final_parts:
            return "\n".join(self.final_parts)
        return self.progress.missing_answer()
