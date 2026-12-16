"""Explicit, owner-only Telegram host operations, never exposed to the agent model."""

import asyncio
import os
import re
import secrets
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from t_bot.config import HostService, Settings
from t_bot.errors import BotError
from t_bot.sandbox import bounded_process
from t_bot.store import Store

HOST_COMMANDS = {"/health", "/services", "/logs", "/service"}
CONFIRM_SECONDS = 90
LOG_BYTES = 64 * 1024
_GIB = 1024**3
_SECRET = re.compile(
    r"(?i)(authorization|api[_ -]?key|(?:[\w-]*[_-])?token|password|secret|cookie)"
    r"""["']?\s*[:=]\s*.*$"""
)
_BOT_TOKEN = re.compile(r"\b\d{5,}:[A-Za-z0-9_-]{20,}\b")
_URI_CREDENTIALS = re.compile(r"(://)[^/@\s]+:[^/@\s]+(@)")


def redact_logs(text: str, telegram_token: str) -> str:
    if telegram_token:
        text = text.replace(telegram_token, "[приховано]")
    lines = text.splitlines()
    return "\n".join(
        _URI_CREDENTIALS.sub(r"\1[приховано]\2", _BOT_TOKEN.sub("[приховано]", line))
        for line in (_SECRET.sub(r"\1=[приховано]", line) for line in lines)
    )


def read_log_tail(path: Path, lines: int, writable_roots: tuple[Path, ...]) -> str:
    resolved = path.resolve(strict=True)
    if any(resolved.is_relative_to(root) for root in writable_roots):
        raise BotError("Файл журналу має бути поза каталогами, доступними боту для запису.")
    descriptor = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise BotError("Журнал має бути звичайним файлом.")
        stream.seek(max(0, info.st_size - LOG_BYTES))
        data = stream.read(LOG_BYTES)
    if info.st_size > LOG_BYTES:
        _, _, data = data.partition(b"\n")
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def linux_health() -> tuple[int, int, int]:
    with Path("/proc/uptime").open(encoding="ascii") as stream:
        uptime = int(float(stream.read(256).split()[0]))
    stats = {}
    with Path("/proc/meminfo").open(encoding="ascii") as stream:
        for line in stream:
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                stats[key] = int(value.split()[0]) * 1024
    return uptime, stats["MemTotal"], stats["MemAvailable"]


async def host_command(args: list[str], timeout_seconds: int = 8) -> str:
    # No shell or sudo: use fixed OS programs with only the service-manager session variables.
    env = {
        key: os.environ[key]
        for key in ("HOME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
        if key in os.environ
    }
    env.update(PATH="/usr/bin:/bin", LC_ALL="C", SYSTEMD_PAGER="cat", SYSTEMD_COLORS="0")
    try:
        return (await bounded_process(args, timeout_seconds=timeout_seconds, env=env)).decode(
            "utf-8", errors="replace"
        )
    except (OSError, BotError, TimeoutError) as exc:
        # Raw system stderr can contain secrets or unrelated private host information.
        raise BotError("Системна команда не підтверджена. Перевірте службу й права ОС.") from exc


async def mac_health() -> tuple[int, int, int]:
    import time

    boot = await host_command(["/usr/sbin/sysctl", "-n", "kern.boottime"])
    match = re.search(r"\bsec\s*=\s*(\d+)", boot)
    if not match:
        raise ValueError("Missing boot time")
    total = await host_command(["/usr/sbin/sysctl", "-n", "hw.memsize"])
    pages = await host_command(["/usr/bin/vm_stat"])
    size = re.search(r"page size of (\d+) bytes", pages)
    counts = re.findall(r"^Pages (?:free|inactive|speculative):\s+(\d+)", pages, re.MULTILINE)
    if size is None or len(counts) != 3:
        raise ValueError("Missing memory counters")
    available = int(size[1]) * sum(map(int, counts))
    return max(0, int(time.time()) - int(match[1])), int(total), available


@dataclass(frozen=True)
class PendingRestart:
    alias: str
    code: str
    deadline: float


class HostAdmin:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self.pending: dict[int, PendingRestart] = {}

    def allowed(self, user_id: int, chat_id: int) -> bool:
        return user_id > 0 and chat_id == user_id and user_id in self.settings.allowed_user_ids

    async def dispatch(self, command: str, args: list[str], user_id: int, chat_id: int) -> str:
        if not self.allowed(user_id, chat_id):
            raise BotError("Команди хоста доступні лише операторам з ALLOWED_USER_IDS у приваті.")
        match command:
            case "/health" if not args:
                return await self.health()
            case "/services" if not args:
                return await self.services()
            case "/logs" if 1 <= len(args) <= 2:
                lines = int(args[1]) if len(args) == 2 else 30
                return await self.logs(args[0], lines, user_id)
            case "/service":
                return await self.service(args, user_id)
            case _:
                raise BotError("/health · /services · /logs ALIAS [1–100]")

    async def health(self) -> str:
        try:
            if sys.platform.startswith("linux"):
                uptime, total, available = await asyncio.to_thread(linux_health)
            elif sys.platform == "darwin":
                uptime, total, available = await mac_health()
            else:
                raise BotError("Метрики хоста підтримуються на Linux і macOS.")
            disk = await asyncio.to_thread(shutil.disk_usage, self.settings.data_dir)
            load = " / ".join(f"{value:.2f}" for value in os.getloadavg())
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise BotError("Не вдалося прочитати метрики хоста.") from exc
        hours, remainder = divmod(uptime, 3600)
        memory = f"RAM доступно: {available / _GIB:.1f} / {total / _GIB:.1f} GiB"
        if sys.platform == "darwin":
            memory += " (оцінка)"
        return (
            f"Аптайм: {hours} год {remainder // 60} хв\n"
            f"Навантаження 1/5/15 хв: {load}\n"
            f"{memory}\n"
            f"Диск даних вільний: {disk.free / _GIB:.1f} / {disk.total / _GIB:.1f} GiB"
        )

    def lookup(self, alias: str) -> HostService:
        service = self.settings.host_services.get(alias)
        if service is None:
            raise BotError("Службу не налаштовано в HOST_SERVICES.")
        return service

    @staticmethod
    def systemctl(service: HostService) -> list[str]:
        if not service.name.endswith(".service"):
            raise BotError("Для Linux у HOST_SERVICES потрібен повний unit із суфіксом .service.")
        return ["/usr/bin/systemctl", f"--{service.scope}", "--no-ask-password", "--no-pager"]

    @staticmethod
    def launchd_target(service: HostService) -> str:
        domain = "system" if service.scope == "system" else f"gui/{os.getuid()}"
        return f"{domain}/{service.name}"

    async def state(self, service: HostService) -> str:
        if sys.platform.startswith("linux"):
            data = await host_command(
                [
                    *self.systemctl(service),
                    "show",
                    "--property=LoadState,ActiveState",
                    "--",
                    service.name,
                ]
            )
            values = dict(line.split("=", 1) for line in data.splitlines() if "=" in line)
            return (
                values.get("ActiveState", "невідомо")
                if values.get("LoadState") == "loaded"
                else "не завантажена"
            )
        if sys.platform == "darwin":
            data = await host_command(["/bin/launchctl", "print", self.launchd_target(service)])
            match = re.search(r"^\s*state\s*=\s*([a-zA-Z -]+)\s*$", data, re.MULTILINE)
            return match[1].strip() if match else "невідомо"
        raise BotError("Керування службами підтримується на Linux і macOS.")

    async def services(self) -> str:
        slots = asyncio.Semaphore(3)

        async def inspect(alias: str, service: HostService) -> str:
            try:
                async with slots, asyncio.timeout(4):
                    state = await self.state(service)
            except (BotError, TimeoutError):
                state = "стан не підтверджено"
            return f"{alias}: {state}"

        result = await asyncio.gather(
            *(inspect(alias, service) for alias, service in self.settings.host_services.items())
        )
        return "\n".join(result) or "Список HOST_SERVICES порожній."

    async def logs(self, alias: str, lines: int, user_id: int) -> str:
        if not 1 <= lines <= 100:
            raise BotError("Укажіть від 1 до 100 рядків.")
        service = self.lookup(alias)
        await self.store.retry_write(lambda: self.store.audit(user_id, "host.logs", alias))
        if service.log_file is not None:
            try:
                data = await asyncio.to_thread(
                    read_log_tail,
                    service.log_file,
                    lines,
                    (self.settings.filesystem_root, self.settings.extensions_dir),
                )
            except OSError as exc:
                raise BotError("Налаштований журнал недоступний.") from exc
        elif sys.platform.startswith("linux"):
            self.systemctl(service)  # Validate that the configured target is a systemd unit.
            selector = "--user-unit" if service.scope == "user" else "--unit"
            data = await host_command(
                [
                    "/usr/bin/journalctl",
                    f"--{service.scope}",
                    "--no-pager",
                    "--quiet",
                    "--output=cat",
                    f"--lines={lines}",
                    f"{selector}={service.name}",
                ]
            )
        else:
            raise BotError("Для журналу macOS явно задайте log_file у HOST_SERVICES.")
        text = redact_logs(data, self.settings.telegram_bot_token.get_secret_value())
        return text[-6000:] or "Журнал порожній або немає доступних записів."

    async def service(self, args: list[str], user_id: int) -> str:
        self.pending = {
            key: item for key, item in self.pending.items() if item.deadline > monotonic()
        }
        match args:
            case ["restart", alias]:
                if not self.lookup(alias).restart:
                    raise BotError("Перезапуск цієї служби не дозволено.")
                code = secrets.token_hex(8)
                self.pending[user_id] = PendingRestart(alias, code, monotonic() + CONFIRM_SECONDS)
                return (
                    f"Перезапустити {alias}? Підтвердіть за {CONFIRM_SECONDS} с: "
                    f"/service confirm {code}"
                )
            case ["confirm", code]:
                return await self.confirm_restart(code, user_id)
            case _:
                raise BotError("/service restart ALIAS · /service confirm КОД")

    async def confirm_restart(self, code: str, user_id: int) -> str:
        pending = self.pending.get(user_id)
        if pending is None or not code.isascii() or not secrets.compare_digest(pending.code, code):
            raise BotError("Код неправильний або прострочений.")
        del self.pending[user_id]
        service = self.lookup(pending.alias)
        if not service.restart:
            raise BotError("Перезапуск цієї служби не дозволено.")
        await self.store.retry_write(
            lambda: self.store.audit(user_id, "host.service.restart_requested", pending.alias)
        )
        try:
            await self.restart(service)
        except BotError:
            raise BotError(
                "Перезапуск не підтверджено. Перевірте /services; повтору не було."
            ) from None
        return f"{pending.alias}: перезапуск підтверджено, служба запущена."

    async def restart(self, service: HostService) -> None:
        if sys.platform.startswith("linux"):
            args = [*self.systemctl(service), "restart", "--", service.name]
            ready = "active"
        elif sys.platform == "darwin":
            args = ["/bin/launchctl", "kickstart", "-k", self.launchd_target(service)]
            ready = "running"
        else:
            raise BotError("Платформа не підтримується.")
        await host_command(args, timeout_seconds=15)
        for delay in (0, 0.5, 1):
            if delay:
                await asyncio.sleep(delay)
            if await self.state(service) == ready:
                return
        raise BotError("Служба не перейшла в активний стан.")
