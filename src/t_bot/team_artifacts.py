"""Спільні файли поточних етапів розробки одного розширення."""

import copy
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
from t_bot.extension_files import write_file

_MAX_FILE_BYTES = 4 * 1024 * 1024
_ID = re.compile(r"[0-9a-f]{32}")
_KIND = re.compile(r"[a-zA-Z0-9_-]{1,80}")
SECTIONS = {
    "1": ("objective", "Мета"),
    "2": ("requirements", "Вимоги"),
    "3": ("acceptance_criteria", "Критерії приймання"),
    "4": ("happy_path", "Успішні сценарії"),
    "5": ("failure_path", "Обробка помилок"),
    "6": ("tool_contract", "Публічний контракт (JSON)"),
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


def _specification(spec: dict) -> bytes:
    sections = ["# Технічне завдання"]
    for key, label in SECTIONS.values():
        if key not in spec:
            continue
        value = spec[key]
        if key == "tool_contract":
            body = "```json\n" + _json_bytes(value).decode() + "\n```"
        elif isinstance(value, list):
            body = "\n".join(f"- {item}" for item in value)
        else:
            body = str(value)
        sections.append(f"## {label}\n\n{body}")
    return ("\n\n".join(sections) + "\n").encode()


def _working_files(kind: str, payload: dict) -> dict[str, bytes]:
    if kind in {"specification-draft", "specification", "approved-specification"}:
        return {"specification.md": _specification(payload)}
    if kind in {"installed", "developer-candidate", "validated-candidate"}:
        files = {"extension.py": payload["source"].encode()}
        if "manifest" in payload:
            files["manifest.json"] = _json_bytes(payload["manifest"])
        return files
    if kind == "qa-suite":
        return {"tests.py": payload["tests"].encode()}
    return {}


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


class ArtifactStore:
    """Проміжні відповіді живуть у пам’яті тільки протягом поточного запуску."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._latest: dict[str, tuple[ArtifactRef, dict]] = {}
        self._checksums: dict[str, str] = {}

    def _read(self, checksums: dict[str, str]) -> dict[str, str]:
        _require_directory(self.directory.parent)
        _require_directory(self.directory)
        contents = {}
        for name, digest in checksums.items():
            data = _read_file(self.directory / name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Working file changed")
            contents[name] = data.decode()
        return contents

    def _write(self, files: dict[str, bytes]) -> dict[str, str]:
        _require_directory(self.directory.parent)
        self.directory.mkdir(mode=0o700, exist_ok=True)
        _require_directory(self.directory)
        checksums = {}
        for name, data in files.items():
            if len(data) > _MAX_FILE_BYTES:
                raise ValueError("Working file exceeds size limit")
            digest = hashlib.sha256(data).hexdigest()
            if self._checksums.get(name) != digest:
                write_file(self.directory / name, data)
            checksums[name] = digest
        return checksums

    async def publish(
        self, kind: str, payload: dict, *, inputs: dict[str, str] | None = None
    ) -> ArtifactRef:
        if not _KIND.fullmatch(kind) or any(not _ID.fullmatch(i) for i in (inputs or {}).values()):
            raise ArtifactError("Некоректне посилання на етап.")
        try:
            files = _working_files(kind, payload)
            checksums = await run_sync_operation(self._write, files) if files else {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ArtifactError("Не вдалося записати робочі файли.") from exc
        self._checksums.update(checksums)
        reference: ArtifactRef = {
            "id": uuid4().hex,
            "kind": kind,
            "inputs": dict(inputs or {}),
            "files": checksums,
        }
        self._latest[kind] = (reference, copy.deepcopy(payload))
        return copy.deepcopy(reference)

    async def _verified(self, checksums: dict[str, str]) -> dict[str, str]:
        if not checksums:
            return {}
        try:
            return await run_sync_operation(self._read, checksums)
        except (OSError, ValueError) as exc:
            raise ArtifactError("Робочі файли розширення змінено або втрачено.") from exc

    async def working_copy(self) -> dict[str, str]:
        return await self._verified(self._checksums)

    async def load(self, reference: ArtifactRef) -> dict:
        entry = self._latest.get(reference["kind"])
        if not entry or entry[0] != reference:
            raise ArtifactError("Застаріле посилання на результат етапу.")
        await self._verified(entry[0]["files"])
        return copy.deepcopy(entry[1])
