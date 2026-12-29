import hashlib
import json

import pytest

from t_bot.errors import BotError
from t_bot.extension_files import ExtensionFiles
from t_bot.extensions import Extensions

SOURCE = b"def invoke(payload): return payload"


@pytest.mark.parametrize(("enabled", "selected"), [(True, 1), (False, 2)])
def test_imports_active_or_latest_disabled_extension(
    components, store, settings, enabled, selected
):
    _, registry, sandbox, _ = components
    root = settings.extensions_dir / "echo"
    with store.transaction() as db:
        db.execute("DROP TABLE extensions")
        db.execute("CREATE TABLE extensions(id,version,manifest,active,deleted)")
        for number in (1, 2):
            legacy = root / str(number)
            legacy.mkdir(parents=True)
            source = SOURCE + f"  # {number}".encode()
            (legacy / "extension.py").write_bytes(source)
            (legacy / "tests.py").write_text(f"# {number}")
            data = {
                "manifest": {
                    "id": "echo",
                    "kind": "tool",
                    "description": "Echo",
                    "example_usage": "Echo",
                    "version": number,
                },
                "digest": hashlib.sha256(source).hexdigest(),
            }
            db.execute(
                "INSERT INTO extensions VALUES ('echo',?,?,?,0)",
                (number, json.dumps(data), enabled and number == 1),
            )
    migrated = Extensions(settings, store, sandbox, registry.ollama)
    record = migrated.get("echo", include_disabled=True)
    assert record.active == enabled
    assert len(migrated.records(active_only=False)) == 1
    assert (
        migrated.verified_source(record, root)
        == (root / str(selected) / "extension.py").read_bytes()
    )
    assert (root / "tests.py").read_text() == f"# {selected}"
    assert "version" not in json.loads((root / "manifest.json").read_text())
    assert "version" not in {
        row["name"] for row in store.connection.execute("PRAGMA table_info(extensions)")
    }


def test_restart_restores_only_uncommitted_working_files(settings, store):
    directory = settings.extensions_dir / "echo"
    directory.mkdir(parents=True)
    (directory / "extension.py").write_text("unfinished")
    (directory / "tests.py").write_text("unfinished")
    (directory / "notes.txt").write_text("keep")
    with store.transaction() as db:
        db.execute(
            "INSERT INTO extension_edits VALUES ('echo',?,?,NULL,?)", (SOURCE, b"{}", b"previous")
        )
    ExtensionFiles(settings.extensions_dir, store)
    assert (directory / "extension.py").read_bytes() == SOURCE
    assert (directory / "manifest.json").read_bytes() == b"{}"
    assert not (directory / "tests.py").exists()
    assert (directory / "specification.md").read_bytes() == b"previous"
    assert (directory / "notes.txt").read_text() == "keep"
    assert store.connection.execute("SELECT * FROM extension_edits").fetchall() == []


def test_edit_refuses_linked_file(settings, store, tmp_path):
    files = ExtensionFiles(settings.extensions_dir, store)
    directory = files.directory("echo")
    directory.mkdir(parents=True)
    (directory / "extension.py").symlink_to(tmp_path / "outside")
    with pytest.raises(BotError):
        with files.edit("echo"):
            pytest.fail("linked file accepted")
