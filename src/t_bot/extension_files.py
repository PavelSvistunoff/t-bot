"""Робочі файли розширення та відновлення перерваних змін."""

import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from t_bot.errors import BotError
from t_bot.store import Store

FILES = ("extension.py", "manifest.json", "tests.py")
WORKING_FILES = (*FILES, "specification.md")


def write_file(path: Path, data: bytes | None) -> None:
    if path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise BotError("Символічні посилання в сховищі розширень заборонені.")
    if data is None:
        path.unlink(missing_ok=True)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def extension_directory(root: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name):
        raise BotError("Некоректний ID розширення.")
    path = root / name
    if root.is_symlink() or path.is_symlink():
        raise BotError("Символічні посилання в сховищі розширень заборонені.")
    return path


class ExtensionFiles:
    def __init__(self, root: Path, store: Store):
        self.root = root
        self.store = store
        for row in store.connection.execute("SELECT id FROM extension_edits").fetchall():
            self.restore(row[0])

    def directory(self, name: str) -> Path:
        return extension_directory(self.root, name)

    @staticmethod
    def read(path: Path) -> bytes | None:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise BotError("Очікується звичайний файл розширення.")
        if not path.exists():
            return None
        if path.stat().st_size > 2_000_000:
            raise BotError("Файл розширення завеликий.")
        return path.read_bytes()

    @contextmanager
    def edit(self, name: str) -> Iterator[Path]:
        directory = self.directory(name)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        originals = [self.read(directory / file) for file in WORKING_FILES]
        with self.store.transaction() as db:
            db.execute("INSERT INTO extension_edits VALUES (?,?,?,?,?)", (name, *originals))
        try:
            yield directory
        finally:
            self.restore(name)

    def restore(self, name: str) -> None:
        row = self.store.connection.execute(
            "SELECT source,manifest,tests,specification FROM extension_edits WHERE id=?", (name,)
        ).fetchone()
        if row is None:
            return
        directory = self.directory(name)
        for file, data in zip(WORKING_FILES, row, strict=True):
            write_file(directory / file, data)
        with self.store.transaction() as db:
            db.execute("DELETE FROM extension_edits WHERE id=?", (name,))
