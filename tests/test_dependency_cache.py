import asyncio
import json
from pathlib import Path

import pytest

from t_bot.dependencies import DependencyResolver
from t_bot.errors import BotError


async def test_resolver_cache_is_bounded_and_reuses_most_recently_used(settings, monkeypatch):
    calls = []

    async def resolve(command, **kwargs):
        name = command[-1]
        calls.append(name)
        report = Path(command[command.index("--report") + 1])
        await asyncio.to_thread(
            report.write_text,
            json.dumps(
                {
                    "version": "1",
                    "install": [
                        {
                            "download_info": {"url": f"https://example.org/{name}.whl"},
                            "metadata": {"name": name, "version": "1.0"},
                        }
                    ],
                }
            ),
        )
        return b""

    monkeypatch.setattr(DependencyResolver, "CACHE_CAPACITY", 4)
    resolver = DependencyResolver(settings, resolve)
    assert await resolver.resolve(["first"]) == ["first==1.0"]
    await resolver.resolve(["second"])
    first = await resolver.resolve(["first"])
    first.clear()
    await resolver.resolve(["third"])
    assert len(resolver.cache) == 4
    assert await resolver.resolve(["first"]) == ["first==1.0"]
    assert calls == ["first", "second", "third"]
    await resolver.resolve(["second"])
    assert calls[-1] == "second"


@pytest.mark.parametrize("kind", ["regular_file", "symlink"])
async def test_dependency_cache_requires_real_directory(components, tmp_path, kind):
    _, _, sandbox, _ = components
    destination = sandbox.dependency_path([])
    if kind == "regular_file":
        destination.write_text("not a directory")
    else:
        target = tmp_path / "another-directory"
        target.mkdir()
        destination.symlink_to(target, target_is_directory=True)
    with pytest.raises(BotError, match="Кеш залежностей"):
        await sandbox.provision([])
