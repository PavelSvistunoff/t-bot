"""Immutable, integrity-checked file handoffs for one extension build."""

import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from t_bot.blocking_io import run_sync_operation
from t_bot.errors import BotError

_MAX_FILE_BYTES = 4 * 1024 * 1024
_ID = re.compile(r"[0-9a-f]{32}")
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
    return {"data.json": _json_bytes(remaining), **contents}


def _decode(contents: dict[str, bytes]) -> dict:
    result = json.loads(contents["data.json"])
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


def _write_file(path: Path, contents: bytes) -> None:
    if len(contents) > _MAX_FILE_BYTES:
        raise ValueError("Artifact file exceeds size limit")
    with path.open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o600)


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
    """Publish complete stage bundles, then load exact bytes for the next stage.

    Paths and filenames are host-owned. A model supplies only data, never a
    destination or a permission. Bundles are append-only within one build.
    """

    def __init__(self, build_directory: Path):
        self.directory = build_directory / "artifacts"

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
            "inputs": inputs,
            "files": {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()},
        }
        # The final directory becomes visible only after every file has been written.
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=self.directory) as temporary:
            staging = Path(temporary) / "bundle"
            staging.mkdir(mode=0o700)
            for name, value in contents.items():
                _write_file(staging / name, value)
            _write_file(staging / "artifact.json", _json_bytes(reference))
            staging.rename(self._path(reference))
        return reference

    def _path(self, reference: ArtifactRef) -> Path:
        return self.directory / f"{reference['kind']}--{reference['id']}"

    def _load(self, reference: ArtifactRef) -> dict:
        if not _ID.fullmatch(reference["id"]) or not _KIND.fullmatch(reference["kind"]):
            raise ValueError("Invalid artifact reference")
        _require_directory(self.directory.parent)
        _require_directory(self.directory)
        directory = self._path(reference)
        _require_directory(directory)
        if json.loads(_read_file(directory / "artifact.json")) != reference:
            raise ValueError("Artifact reference mismatch")
        names = reference["files"]
        allowed = {"data.json", *_TEXT_FILES.values(), *_JSON_FILES.values()}
        if "data.json" not in names or not names.keys() <= allowed:
            raise ValueError("Unexpected artifact files")
        contents = {}
        for name, digest in names.items():
            value = _read_file(directory / name)
            if hashlib.sha256(value).hexdigest() != digest:
                raise ValueError("Artifact digest mismatch")
            contents[name] = value
        return _decode(contents)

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
