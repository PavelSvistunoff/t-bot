from pathlib import Path

import pytest

from t_bot.config import Settings
from t_bot.errors import BotError
from t_bot.extension_team import _read_developer_rules


def test_bundled_developer_rules_ignore_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("AGENTS.md").write_text("Unrelated working-directory instructions", encoding="utf-8")

    rules = _read_developer_rules(None)

    assert rules.startswith("# Runtime rules for Developer")
    assert "Unrelated" not in rules


def test_configured_developer_rules_are_read_from_explicit_path(tmp_path, monkeypatch):
    custom = tmp_path / "custom.md"
    custom.write_text("Правила\n" * 5000, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXTENSION_DEVELOPER_RULES_FILE", "custom.md")
    settings = Settings(_env_file=None)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    assert (
        _read_developer_rules(settings.extension_developer_rules_file)
        == ("Правила\n" * 5000)[:20_000]
    )


@pytest.mark.parametrize("content", [None, b"", b"\xff"])
def test_bad_developer_override_is_reported(tmp_path, content):
    source = tmp_path / "custom.md"
    if content is not None:
        source.write_bytes(content)

    with pytest.raises(BotError, match="Developer"):
        _read_developer_rules(source)


def test_developer_override_cannot_resolve_inside_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    alias = tmp_path / "rules.md"
    alias.symlink_to(workspace / "rules.md")
    monkeypatch.setenv("EXTENSION_DEVELOPER_RULES_FILE", str(alias))

    with pytest.raises(ValueError, match="outside bot-writable"):
        Settings(_env_file=None, filesystem_root=workspace)
