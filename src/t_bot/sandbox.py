"""OS-enforced subprocess isolation: Seatbelt on macOS, bubblewrap on Linux."""

import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import sysconfig
import tempfile
from contextlib import suppress
from pathlib import Path

from t_bot.config import Settings
from t_bot.dependencies import DependencyResolver
from t_bot.errors import BotError
from t_bot.extension_permissions import permission_allowed
from t_bot.filesystem import (
    BLOCKED_COMPONENTS,
    FileSystem,
    private_workspace_paths,
    validate_workspace_root,
)
from t_bot.image_quality import IMAGE_SUFFIXES
from t_bot.manifest import validate_dependency_list

MAX_OUTPUT_BYTES = 128_000
_QA_ACTIONS = {"test", "reference", "image_probe"}
_SUPPORTED_ACTIONS = _QA_ACTIONS | {"probe", "inspect_image", "validate", "invoke"}


async def _start_isolated_process(
    command: list[str], cwd: Path | None, env: dict[str, str] | None = None
) -> asyncio.subprocess.Process:
    try:
        return await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            start_new_session=True,
            env=env
            if env is not None
            else {
                "PATH": "/usr/bin:/bin",
                "HOME": str(cwd or "/tmp"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "DO_NOT_TRACK": "1",
                "LANG": "en_US.UTF-8",
            },
        )
    except FileNotFoundError as exc:
        raise BotError("Відсутній виконуваний файл для ізоляції процесу.") from exc


async def _read_limited_output(
    stream: asyncio.StreamReader, output_exceeded: asyncio.Event
) -> bytes:
    chunks = bytearray()
    while chunk := await stream.read(8192):
        remaining = MAX_OUTPUT_BYTES - len(chunks)
        chunks.extend(chunk[:remaining])
        if len(chunk) > remaining:
            # Keep draining until cleanup stops the process; wait() can depend on EOF.
            output_exceeded.set()
    return bytes(chunks)


async def _monitor_process_memory(process: asyncio.subprocess.Process, memory_mb: int) -> None:
    # Seatbelt denies fork; RSS of this single process is the total extension RSS.
    while process.returncode is None:
        probe = await asyncio.create_subprocess_exec(
            "/bin/ps",
            "-o",
            "rss=",
            "-p",
            str(process.pid),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await probe.communicate()
        except asyncio.CancelledError:
            # The probe is a separate host child, not part of the tested process group.
            with suppress(ProcessLookupError):
                probe.kill()
            await probe.communicate()
            raise
        if output.strip() and int(output.strip()) > memory_mb * 1024:
            raise BotError("Розширення перевищило ліміт пам’яті.")
        await asyncio.sleep(0.1)


async def _write_process_input(stream: asyncio.StreamWriter, input_data: bytes) -> None:
    try:
        stream.write(input_data)
        await stream.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass  # The child exited early. Report its exit code and captured stderr.
    finally:
        stream.close()


async def _communicate_with_process(
    process: asyncio.subprocess.Process, input_data: bytes, output_exceeded: asyncio.Event
) -> tuple[bytes, bytes]:
    assert process.stdin and process.stdout and process.stderr
    output, error, _ = await asyncio.gather(
        _read_limited_output(process.stdout, output_exceeded),
        _read_limited_output(process.stderr, output_exceeded),
        _write_process_input(process.stdin, input_data),
    )
    await process.wait()
    return output, error


async def _await_process_output(
    communication: asyncio.Task[tuple[bytes, bytes]],
    monitor: asyncio.Task[None],
    overflow: asyncio.Task[bool],
    output_exceeded: asyncio.Event,
) -> tuple[bytes, bytes]:
    done, _ = await asyncio.wait(
        [monitor, communication, overflow], return_when=asyncio.FIRST_COMPLETED
    )
    if monitor in done:
        await monitor
    if output_exceeded.is_set():
        raise BotError("Розширення перевищило ліміт виводу.")
    # The caller must kill the group before cancelling stream readers.
    output, error = await asyncio.shield(communication)
    if output_exceeded.is_set():
        raise BotError("Розширення перевищило ліміт виводу.")
    return output, error


async def _cleanup_process_group(
    process: asyncio.subprocess.Process,
    communication: asyncio.Task[tuple[bytes, bytes]],
    monitor: asyncio.Task[None],
    overflow: asyncio.Task[bool],
) -> None:
    # Descendants may still hold pipe descriptors after the session leader exits.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    monitor.cancel()
    overflow.cancel()
    try:
        # Let pipe readers reach EOF before cancellation so paused transports can close.
        async with asyncio.timeout(2):
            await asyncio.gather(
                asyncio.shield(communication), process.wait(), return_exceptions=True
            )
    except TimeoutError:
        pass
    finally:
        communication.cancel()
        await asyncio.gather(monitor, communication, overflow, return_exceptions=True)


async def bounded_process(
    command: list[str],
    *,
    input_data: bytes = b"",
    timeout_seconds: int,
    cwd: Path | None = None,
    memory_mb: int = 512,
    env: dict[str, str] | None = None,
) -> bytes:
    """Run one isolated process with bounded time, output and memory."""
    process = await _start_isolated_process(command, cwd, env)
    output_exceeded = asyncio.Event()
    monitor = asyncio.create_task(_monitor_process_memory(process, memory_mb))
    communication = asyncio.create_task(
        _communicate_with_process(process, input_data, output_exceeded)
    )
    overflow = asyncio.create_task(output_exceeded.wait())
    try:
        async with asyncio.timeout(timeout_seconds):
            output, error = await _await_process_output(
                communication, monitor, overflow, output_exceeded
            )
        if process.returncode:
            raise BotError(
                f"Ізольована операція не вдалася (код {process.returncode}): "
                + error.decode(errors="replace")[-1500:]
            )
        return output
    finally:
        await _cleanup_process_group(process, communication, monitor, overflow)


class Sandbox:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dependencies_dir = settings.data_dir / "dependencies"
        if self.dependencies_dir.is_symlink():
            raise BotError("Каталог кешу залежностей не може бути символічним посиланням.")
        self.dependencies_dir.mkdir(exist_ok=True, mode=0o700)
        self.provision_lock = asyncio.Lock()
        self.resolver = DependencyResolver(settings, self._dependency_process)

    async def _dependency_process(self, command: list[str], **kwargs) -> bytes:
        return await bounded_process(command, **kwargs)

    async def prepare_dependencies(self, requirements: list[str]) -> list[str]:
        pins = await self.resolver.resolve(requirements)
        await self.provision(pins)
        return pins

    def dependency_path(self, dependencies: list[str]) -> Path:
        digest = hashlib.sha256("\n".join(sorted(dependencies)).encode()).hexdigest()[:20]
        return self.dependencies_dir / digest

    def _read_paths(self, extension_dir: Path, dependencies: Path) -> list[Path]:
        return list(
            dict.fromkeys(
                path.resolve()
                for path in (
                    Path(sys.prefix),
                    Path(sys.base_prefix),
                    extension_dir,
                    Path(__file__).with_name("sandbox_worker.py"),
                    dependencies,
                )
            )
        )

    def workspace_root(self) -> Path:
        """Validate a persistent workspace that cannot expose the host's private runtime state."""
        protected = (
            self.settings.data_dir,
            self.settings.extensions_dir,
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
            Path(__file__).parent.resolve(),
            Path.cwd() / "AGENTS.md",
        )
        root = validate_workspace_root(self.settings.filesystem_root, protected)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        return root

    def _require_unmounted_workspace(self, reads: list[Path]) -> None:
        """Fail closed if the configured workspace would overlap runtime read mounts."""
        persistent = self.settings.filesystem_root.resolve()
        system_paths = (
            (
                "/System/Library",
                "/usr/lib",
                "/Library/Apple",
                "/usr/share/zoneinfo",
                "/private/etc/ssl",
                "/private/etc/hosts",
                "/private/etc/resolv.conf",
            )
            if sys.platform == "darwin"
            else ("/usr", "/lib", "/lib64", "/etc/ssl/certs", "/etc/hosts", "/etc/resolv.conf")
        )
        if any(
            persistent.is_relative_to(path) or path.is_relative_to(persistent)
            for path in [*reads, *(Path(path).resolve() for path in system_paths)]
        ):
            raise BotError("Ізоляція без workspace потребує окремого від runtime каталогу.")

    def command(
        self,
        directory: Path,
        dependencies: Path,
        *,
        test_workspace: Path | None = None,
        validation_workspace: Path | None = None,
        offline: bool = False,
        exclude_workspace: bool = False,
    ) -> list[str]:
        worker = str(Path(__file__).with_name("sandbox_worker.py").resolve())
        python = str(Path(sys.executable).absolute())
        reads = self._read_paths(directory, dependencies)
        if exclude_workspace:
            self._require_unmounted_workspace(reads)
        writable_names = ("tmp",)
        root = test_workspace or validation_workspace or self.workspace_root()
        allow_network = test_workspace is None and not offline
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            return self._seatbelt_command(
                directory, root, reads, writable_names, python, worker, allow_network=allow_network
            )
        if sys.platform.startswith("linux") and shutil.which("bwrap"):
            return self._bubblewrap_command(
                directory, root, reads, writable_names, python, worker, allow_network=allow_network
            )
        raise BotError("Ізоляція недоступна: потрібні macOS sandbox-exec або Linux bubblewrap.")

    @staticmethod
    def _seatbelt_command(
        directory: Path,
        root: Path,
        reads: list[Path],
        writable_names: tuple[str, ...],
        python: str,
        worker: str,
        *,
        allow_network: bool,
    ) -> list[str]:
        literals = " ".join(f"(subpath {json.dumps(str(path))})" for path in reads)
        writable = " ".join(
            f"(subpath {json.dumps(str(directory / name))})" for name in writable_names
        )
        writable += f" (subpath {json.dumps(str(root))})"
        executables = [Path(python).resolve()]
        framework = sysconfig.get_config_var("PYTHONFRAMEWORK")
        if framework:
            # Framework Python's launcher replaces itself with the bundled interpreter.
            # Permit that exact executable, while process-fork remains denied.
            interpreter = (
                Path(sys.base_prefix)
                / "Resources"
                / f"{framework}.app"
                / "Contents/MacOS"
                / framework
            )
            if interpreter.is_file():
                executables.append(interpreter.resolve())
        executable_literals = " ".join(f"(literal {json.dumps(str(path))})" for path in executables)
        profile = (
            "(version 1)(deny default)(allow signal (target self))"
            "(allow sysctl-read)"
            '(allow file-read-metadata)(allow file-read* (literal "/"))'
            f"(allow file-read* {literals} "
            '(subpath "/System/Library") (subpath "/usr/lib") '
            '(subpath "/Library/Apple") (subpath "/usr/share/zoneinfo") '
            '(literal "/dev/urandom") (literal "/dev/random") (literal "/dev/null"))'
            f'(allow file-write* {writable} (literal "/dev/null"))'
            f"(allow file-read* {writable})"
            f"(allow process-exec {executable_literals})"
        )
        profile += (
            "(allow network*)"
            '(allow mach-lookup (global-name "com.apple.system.opendirectoryd.libinfo"))'
            '(allow file-read* (literal "/private/etc/hosts") '
            '(literal "/private/etc/resolv.conf") (literal "/private/etc/services") '
            '(literal "/private/etc/protocols") (literal "/private/etc/ssl/cert.pem") '
            '(subpath "/private/etc/ssl/certs"))'
        )
        if not allow_network:
            profile += "(deny network*)"
        components = "|".join(re.escape(name) for name in sorted(BLOCKED_COMPONENTS))
        private_pattern = (
            "^" + re.escape(str(root)) + "/(.*/)?(" + components + "|\\.env[^/]*)(/|$)"
        )
        profile += (
            f"(deny file-read* file-write* (regex {json.dumps(private_pattern)}))(deny file-link)"
        )
        for path in private_workspace_paths(root):
            profile += f"(deny file-read* file-write* (subpath {json.dumps(str(path))}))"
        return ["/usr/bin/sandbox-exec", "-p", profile, python, "-I", worker]

    @staticmethod
    def _bubblewrap_command(
        directory: Path,
        root: Path,
        reads: list[Path],
        writable_names: tuple[str, ...],
        python: str,
        worker: str,
        *,
        allow_network: bool,
    ) -> list[str]:
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
        ]
        if allow_network:
            command += ["--share-net"]
        network_files = [
            Path("/etc/resolv.conf"),
            Path("/etc/hosts"),
            Path("/etc/nsswitch.conf"),
            Path("/etc/ssl/certs"),
            Path("/etc/ssl/cert.pem"),
        ]
        for path in [Path("/usr"), Path("/lib"), Path("/lib64"), *reads, *network_files]:
            if path.exists():
                command += ["--ro-bind", str(path), str(path)]
        for name in writable_names:
            path = directory / name
            command += ["--bind", str(path), str(path)]
        command += ["--bind", str(root), str(root)]
        for path in private_workspace_paths(root):
            if path.is_dir():
                command += ["--tmpfs", str(path)]
            else:
                command += ["--ro-bind", "/dev/null", str(path)]
        return command + ["--chdir", str(directory), python, "-I", worker]

    async def ready(self) -> bool:
        try:
            await self.execute(None, {}, "probe", {})
            return True
        except (BotError, TimeoutError):
            return False

    async def provision(self, dependencies: list[str]) -> None:
        try:
            dependencies = validate_dependency_list(dependencies)
        except ValueError as exc:
            raise BotError(str(exc)) from exc
        self.resolver.check_allowed(dependencies)
        destination = self.dependency_path(dependencies)
        async with self.provision_lock:
            if self.dependencies_dir.is_symlink() or destination.is_symlink():
                raise BotError("Кеш залежностей не може містити символічний шлях монтування.")
            if destination.exists():
                if not destination.is_dir():
                    raise BotError("Кеш залежностей має бути звичайним каталогом.")
                return
            if not dependencies:
                destination.mkdir(mode=0o755)
                return
            # Wheels only; no setup.py, source builds or package-provided executables run.
            # Transitive dependencies must also be pinned and included in the manifest.
            staging = Path(tempfile.mkdtemp(dir=self.dependencies_dir))
            try:
                import pip  # type: ignore[import-not-found]

                pip_main = Path(pip.__file__).parent / "__main__.py"
                await bounded_process(
                    [
                        sys.executable,
                        "-I",
                        str(pip_main),
                        "install",
                        "--isolated",
                        "--no-cache-dir",
                        "--only-binary=:all:",
                        "--no-deps",
                        "--target",
                        str(staging),
                        *dependencies,
                    ],
                    timeout_seconds=180,
                )
                # Same-filesystem rename is the commit point; do not yield while publishing.
                os.rename(staging, destination)
            except ImportError as exc:
                raise BotError("Установіть pip у середовище: python -m ensurepip.") from exc
            finally:
                await asyncio.to_thread(shutil.rmtree, staging, ignore_errors=True)

    def seed_validation_workspace(self, root: Path, example: dict) -> None:
        """Stage only explicitly named examples, with no writable reference to real files."""
        paths = sorted(
            {
                value
                for name, value in example.items()
                if isinstance(value, str)
                and (name in {"path", "file", "filename"} or name.endswith(("_path", "_file")))
                and 0 < len(value) <= 4096
                and not Path(value).is_absolute()
            }
        )
        if not paths:
            return
        filesystem = FileSystem(self.workspace_root(), self.settings.filesystem_max_file_bytes, ())
        remaining = min(self.settings.attachment_max_bytes, 1_048_576)
        for value in paths[:16]:
            try:
                _, data = filesystem.read_attachment(value, remaining, allow_empty=True)
            except (BotError, OSError):
                continue  # A named path may be an output, not an existing input.
            target = root / value
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            remaining -= len(data)

    async def _prepare_execution_workspace(
        self, isolated: Path, action: str, manifest: dict, validation_workspace: Path | None
    ) -> Path:
        if action in _QA_ACTIONS or not permission_allowed(manifest, "workspace"):
            # A private scratch directory contains no persistent user data.
            root = isolated / "qa_workspace"
            root.mkdir()
        elif action == "validate" or validation_workspace is not None:
            root = validation_workspace or (isolated / "validation_workspace")
            root.mkdir(exist_ok=True)
            if action == "validate" and manifest.get("kind") == "tool":
                await asyncio.to_thread(
                    self.seed_validation_workspace, root, manifest.get("example", {})
                )
        else:
            root = await asyncio.to_thread(self.workspace_root)
        return root

    @staticmethod
    def _stage_worker_files(
        isolated: Path,
        directory: Path | None,
        action: str,
        verified_source: bytes | None,
        verified_tests: bytes | None = None,
    ) -> None:
        if verified_source is not None:
            (isolated / "extension.py").write_bytes(verified_source)
        elif directory is not None:
            shutil.copyfile(directory / "extension.py", isolated / "extension.py")
        if action == "test" and verified_tests is not None:
            (isolated / "tests.py").write_bytes(verified_tests)
        elif action == "test" and directory is not None:
            shutil.copyfile(directory / "tests.py", isolated / "tests.py")

    async def _validate_worker_image_paths(self, root: Path, result: dict, manifest: dict) -> None:
        for key in ("file_path", "image_path", "path"):
            path = result.get(key)
            if isinstance(path, str) and Path(path).suffix.casefold() in IMAGE_SUFFIXES:
                if not permission_allowed(manifest, "workspace"):
                    raise BotError("Файловий результат потребує дозволу workspace.")
                filesystem = FileSystem(root, self.settings.attachment_max_bytes, ())
                try:
                    await asyncio.to_thread(
                        filesystem.read_attachment,
                        path,
                        self.settings.attachment_max_bytes,
                    )
                except (BotError, OSError) as exc:
                    raise BotError(
                        "Зображення має бути у FILESYSTEM_ROOT "
                        "і доступне після sandbox; "
                        "TMPDIR призначений лише для тимчасових файлів. " + str(exc)
                    ) from exc

    async def execute(
        self,
        directory: Path | None,
        manifest: dict,
        action: str,
        payload: dict,
        *,
        verified_source: bytes | None = None,
        verified_tests: bytes | None = None,
        validation_workspace: Path | None = None,
        offline: bool = False,
    ) -> dict:
        if action not in _SUPPORTED_ACTIONS:
            raise BotError("Невідома дія ізольованого процесу.")
        dependencies = await self.prepare_dependencies(manifest.get("dependencies", []))
        with tempfile.TemporaryDirectory(prefix="t-bot-isolated-") as temporary:
            isolated = await asyncio.to_thread(Path(temporary).resolve)
            (isolated / "tmp").mkdir()
            root = await self._prepare_execution_workspace(
                isolated, action, manifest, validation_workspace
            )
            self._stage_worker_files(isolated, directory, action, verified_source, verified_tests)
            request = {
                "action": action,
                "manifest": manifest,
                "payload": payload,
                "directory": str(isolated),
                "filesystem_root": str(root),
                "dependencies": str(self.dependency_path(dependencies)),
                "timeout": self.settings.sandbox_timeout_seconds,
                "memory_mb": self.settings.sandbox_memory_mb,
            }
            data = json.dumps(request).encode()
            if len(data) > MAX_OUTPUT_BYTES:
                raise BotError("Завеликий запит до розширення.")
            try:
                output = await bounded_process(
                    await asyncio.to_thread(
                        self.command,
                        isolated,
                        self.dependency_path(dependencies),
                        test_workspace=root if action in _QA_ACTIONS else None,
                        validation_workspace=root
                        if action == "validate"
                        or validation_workspace is not None
                        or not permission_allowed(manifest, "workspace")
                        else None,
                        offline=offline or not permission_allowed(manifest, "network"),
                        exclude_workspace=not permission_allowed(manifest, "workspace"),
                    ),
                    input_data=data,
                    timeout_seconds=self.settings.sandbox_timeout_seconds,
                    cwd=isolated,
                    memory_mb=self.settings.sandbox_memory_mb,
                )
                result = json.loads(output)
                if not isinstance(result, dict):
                    raise BotError("Розширення має повертати JSON-об’єкт.")
                if action in {"validate", "invoke"} and manifest.get("kind") == "tool":
                    await self._validate_worker_image_paths(root, result, manifest)
                return result
            except (ValueError, TimeoutError) as exc:
                raise BotError(
                    "Некоректна відповідь розширення або перевищено час виконання."
                ) from exc
