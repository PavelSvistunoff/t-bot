"""Адреси доказів для конкретної редакції коду та ТЗ."""

import ast
import copy
from collections.abc import Iterator

from t_bot.team_evidence import REVIEW_RESOLUTIONS_SCHEMA, EvidenceError, evidence_text


def _leaves(value: object, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict) and value:
        for key, item in value.items():
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from _leaves(item, f"{path}/{token}")
    elif isinstance(value, list) and value:
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}/{index}")
    else:
        yield path, evidence_text(value)


def _call_sites(source: str) -> dict[int, list[str]]:
    """Синтаксичні цілі викликів, без припущень про динамічні прив’язки."""
    calls: dict[int, list[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            calls.setdefault(node.lineno, []).append(ast.unparse(node.func)[:100])
    return calls


class ReviewReferences:
    """Дозволяє моделі вибирати лише реальні уривки відповідної категорії."""

    def __init__(self, context: dict):
        self.code: dict[str, dict] = {}
        self.basis: dict[str, dict] = {}
        implementation = context["implementation"]
        source = implementation["source"]
        self.calls = _call_sites(source)
        for number, line in enumerate(source.split("\n"), 1):
            if line.strip():
                self.code[f"L{number}"] = {
                    "pointer": "/implementation/source",
                    "quote": line[:1000],
                }
        self._index(self.code, "M", implementation.get("manifest", {}), "/implementation/manifest")
        for key in ("user_request", "quality_rules", "spec"):
            if key in context:
                self._index(self.basis, "B", context[key], "/" + key)

    @staticmethod
    def _index(entries: dict, prefix: str, value: object, path: str) -> None:
        for pointer, text in _leaves(value, path):
            if pointer == path and path not in ("/user_request", "/quality_rules"):
                continue
            if len(pointer) > 300:
                continue
            for start in range(0, len(text), 1000):
                quote = text[start : start + 1000]
                if quote.strip():
                    entries[f"{prefix}{len(entries) + 1}"] = {"pointer": pointer, "quote": quote}

    def schema(self, base: dict) -> dict:
        result = copy.deepcopy(base)
        fields = result["properties"]
        fields["resolutions"] = copy.deepcopy(REVIEW_RESOLUTIONS_SCHEMA)
        code = {"type": "string", "enum": list(self.code)}
        fields["resolutions"]["items"]["properties"]["code"] = code
        finding = fields["findings"]["items"]["properties"]
        finding["code"] = code
        finding["basis"] = {"type": "string", "enum": list(self.basis)}
        return result

    def prompt(self, context: dict) -> dict:
        return {
            **context,
            "source_refs": {
                key: value["quote"].strip()[:80]
                for key, value in self.code.items()
                if key.startswith("L")
            },
            "manifest_refs": {
                key: value["pointer"] for key, value in self.code.items() if key.startswith("M")
            },
            "basis_refs": {
                key: {"path": item["pointer"], "starts_with": item["quote"][:72]}
                for key, item in self.basis.items()
            },
            "direct_call_targets_by_line": self.calls,
        }

    def resolve(self, review: dict) -> dict:
        """Відновлює незмінені цитати перед звичайною перевіркою та арбітражем."""
        resolved = copy.deepcopy(review)
        for field in ("justifications", "resolutions"):
            for item in resolved.get(field, []):
                for key, entries in (("code", self.code), ("basis", self.basis)):
                    ref = item.get(key)
                    if isinstance(ref, str):
                        if ref not in entries:
                            raise EvidenceError(
                                f"Reviewer: невідомий ID для {key}.", "review_scope"
                            )
                        item[key] = entries[ref].copy()
        return resolved
