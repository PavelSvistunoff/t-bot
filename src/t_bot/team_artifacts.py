"""Спільні файли поточних етапів розробки одного розширення."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from t_bot.blocking_io import run_sync_operation
from t_bot.errors import BotError
from t_bot.extension_files import FILES, write_file

_MAX_FILE_BYTES = 4 * 1024 * 1024
_ID = re.compile(r"[0-9a-f]{32}")
_INDEX = "development-files.json"
_STAGE_NAME = re.compile(
    r"stage-[a-zA-Z0-9_-]{1,80}\.(?:json|(?:context|instruction)\.txt|"
    r"(?:extension|tests)\.py|(?:manifest|schema|tool-contract)\.json)"
)
_KIND = re.compile(r"[a-zA-Z0-9_-]{1,80}")
_TEXT_FILES = {
    "source": "extension.py",
    "tests": "tests.py",
    "context": "context.txt",
    "instruction": "instruction.txt",
}
_JSON_FILES = {
    "manifest": "manifest.json",
    "schema": "schema.json",
    "tool_contract": "tool-contract.json",
}


class ArtifactError(BotError):
    """An infrastructure failure, never a model or validation failure."""


class ArtifactRef(TypedDict):
    id: str
    kind: str
    files: dict[str, str]
    inputs: dict[str, str]


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _encode(payload: dict) -> dict[str, bytes]:
    remaining = dict(payload)
    contents = {}
    for field, filename in _TEXT_FILES.items():
        if isinstance(remaining.get(field), str):
            contents[filename] = remaining.pop(field).encode("utf-8")
    for field, filename in _JSON_FILES.items():
        if field in remaining:
            contents[filename] = _json_bytes(remaining.pop(field))
    if remaining:
        contents["data.json"] = _json_bytes(remaining)
    return contents


def _decode(contents: dict[str, bytes]) -> dict:
    result = json.loads(contents.get("data.json", b"{}"))
    if not isinstance(result, dict):
        raise ValueError("Expected an object artifact")
    for field, filename in _TEXT_FILES.items():
        if filename in contents:
            result[field] = contents[filename].decode("utf-8")
    for field, filename in _JSON_FILES.items():
        if filename in contents:
            result[field] = json.loads(contents[filename])
    return result


def _require_directory(path: Path) -> None:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("Artifact directory must not be a symlink or special file")


def _read_file(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Artifact must be a regular file")
        contents = stream.read(_MAX_FILE_BYTES + 1)
    if len(contents) > _MAX_FILE_BYTES:
        raise ValueError("Artifact file exceeds size limit")
    return contents


def _layout(heads: dict[str, ArtifactRef]) -> dict[str, str]:
    """Один поточний файл коду, маніфесту й тестів для всіх ролей."""
    paths: dict[str, str] = {}
    for reference in reversed(heads.values()):
        for name, digest in reference["files"].items():
            if name in FILES and name not in paths.values():
                paths[digest] = name
    for kind in dict.fromkeys(("specification", "qa-execution", *heads)):
        if kind not in heads:
            continue
        for name, digest in heads[kind]["files"].items():
            if name in FILES or digest in paths:
                continue
            paths[digest] = f"stage-{kind}.json" if name == "data.json" else f"stage-{kind}.{name}"
    return paths


class ArtifactStore:
    """Хост публікує поточні результати етапів прямо в каталозі розширення."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._heads: dict[str, ArtifactRef] = {}
        self._paths: dict[str, str] = {}

    def _previous_files(self) -> dict[str, str]:
        """Приймаємо лише файли, записані хостом, зокрема перед збоєм процесу."""
        try:
            index = json.loads(_read_file(self.directory / _INDEX))
        except FileNotFoundError:
            return {}
        if not isinstance(index, dict):
            raise ValueError("Invalid development file index")
        managed = {}
        for name, checksums in index.items():
            if not _STAGE_NAME.fullmatch(name) or not isinstance(checksums, list):
                raise ValueError("Invalid stage filename or checksum list")
            try:
                digest = hashlib.sha256(_read_file(self.directory / name)).hexdigest()
            except FileNotFoundError:
                continue
            if digest not in checksums:
                raise ValueError("Modified stage file")
            managed[name] = digest
        return managed

    def _read(self, digest: str) -> bytes:
        value = _read_file(self.directory / self._paths[digest])
        if hashlib.sha256(value).hexdigest() != digest:
            raise ValueError("Artifact digest mismatch")
        return value

    def _publish(self, kind: str, payload: dict, inputs: dict[str, str]) -> ArtifactRef:
        if not _KIND.fullmatch(kind):
            raise ValueError("Invalid artifact kind")
        if any(not _ID.fullmatch(value) for value in inputs.values()):
            raise ValueError("Invalid artifact dependency")
        _require_directory(self.directory.parent)
        self.directory.mkdir(mode=0o700, exist_ok=True)
        _require_directory(self.directory)
        contents = _encode(payload)
        reference: ArtifactRef = {
            "id": uuid4().hex,
            "kind": kind,
            "inputs": inputs.copy(),
            "files": {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()},
        }
        heads = self._heads.copy()
        heads.pop(kind, None)
        heads[kind] = reference
        paths = _layout(heads)
        # Спершу перевіряємо всі спільні дані, які можуть змінити шлях.
        pending = {}
        for name, value in contents.items():
            if len(value) > _MAX_FILE_BYTES:
                raise ValueError("Artifact file exceeds size limit")
            digest = reference["files"][name]
            if digest in self._paths:
                self._read(digest)
            else:
                pending[digest] = value
        for digest, path in paths.items():
            if digest in self._paths and self._paths[digest] != path:
                pending[digest] = self._read(digest)
        self._write_changes(paths, pending)
        self._heads, self._paths = heads, paths
        return {**reference, "files": reference["files"].copy(), "inputs": inputs.copy()}

    def _write_changes(self, paths: dict[str, str], pending: dict[str, bytes]) -> None:
        if self._paths == paths and self._heads:
            return
        managed = (
            {name: digest for digest, name in self._paths.items() if name not in FILES}
            if self._heads
            else self._previous_files()
        )
        index = {name: [digest] for digest, name in paths.items() if name not in FILES}
        for name in index.keys() - managed.keys():
            path = self.directory / name
            if path.exists() or path.is_symlink():
                raise ValueError("Stage filename already in use")

        # Перед заміною фіксуємо обидва можливі стани кожного службового файла.
        transition = {name: values.copy() for name, values in index.items()}
        for name, digest in managed.items():
            if digest not in transition.setdefault(name, []):
                transition[name].append(digest)
        write_file(self.directory / _INDEX, _json_bytes(transition))
        for digest, data in pending.items():
            name = paths[digest]
            if managed.get(name) != digest:
                write_file(self.directory / name, data)
        for name in managed.keys() - index.keys():
            (self.directory / name).unlink(missing_ok=True)
        if transition != index:
            write_file(self.directory / _INDEX, _json_bytes(index))

    def _working_copy(self) -> dict[str, str]:
        _require_directory(self.directory.parent)
        _require_directory(self.directory)
        return {
            name: self._read(digest).decode("utf-8")
            for digest, name in self._paths.items()
            if name in FILES
        }

    async def working_copy(self) -> dict[str, str]:
        """Прочитати робочі файли з перевіркою цілісності перед передачею ролі."""
        try:
            return await run_sync_operation(self._working_copy)
        except (OSError, ValueError) as exc:
            raise ArtifactError("Робочі файли розширення змінено або втрачено.") from exc

    def _load(self, reference: ArtifactRef) -> dict:
        if self._heads.get(reference["kind"]) != reference:
            raise ValueError("Stale artifact reference")
        _require_directory(self.directory.parent)
        _require_directory(self.directory)
        return _decode({name: self._read(digest) for name, digest in reference["files"].items()})

    async def publish(
        self, kind: str, payload: dict, *, inputs: dict[str, str] | None = None
    ) -> ArtifactRef:
        try:
            return await run_sync_operation(self._publish, kind, payload, inputs or {})
        except (OSError, ValueError, TypeError) as exc:
            raise ArtifactError("Не вдалося записати артефакт фабрики.") from exc

    async def load(self, reference: ArtifactRef) -> dict:
        try:
            return await run_sync_operation(self._load, reference)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ArtifactError("Артефакт фабрики пошкоджений або недоступний.") from exc
