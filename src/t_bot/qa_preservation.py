"""Захист уже виконаних сценаріїв під час повторної генерації QA."""

import ast
import textwrap
from collections import Counter

from t_bot.errors import BotError


def _asserted_value(statement: ast.stmt) -> ast.expr | None:
    if isinstance(statement, ast.Assert):
        value = statement.test
    elif (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
        and call.func.attr.startswith("assert")
        and call.args
    ):
        value = call.args[0]
        if len(call.args) > 1 and ast.dump(value) == ast.dump(call.args[1]):
            return None
    else:
        return None
    if isinstance(value, ast.Compare) and len(value.ops) == 1:
        if ast.dump(value.left) == ast.dump(value.comparators[0]):
            return None
        return value.left
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "isclose"
        and len(value.args) >= 2
    ):
        if ast.dump(value.args[0]) == ast.dump(value.args[1]):
            return None
        return value.args[0]
    return value


def _entry_calls(node: ast.AST) -> Counter[str]:
    return Counter(
        ast.dump(call)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, (ast.Name, ast.Attribute))
        and (call.func.id if isinstance(call.func, ast.Name) else call.func.attr)
        in {"invoke", "build_agent"}
    )


def _keeps_scenarios(old: object, new: object, failed: list[int]) -> bool:
    """Порівнює структуру без позицій, дозволяє змінити очікування на рядку збою."""
    if isinstance(old, ast.stmt) and isinstance(new, ast.stmt) and old.lineno in failed:
        subject = _asserted_value(old)
        if subject is not None:
            replacement = _asserted_value(new)
            return (
                replacement is not None
                and ast.dump(subject) == ast.dump(replacement)
                and _entry_calls(old) == _entry_calls(new)
            )
    if type(old) is not type(new):
        return False
    if isinstance(old, ast.AST) and isinstance(new, ast.AST):
        return all(
            _keeps_scenarios(value, getattr(new, name, None), failed)
            for name, value in ast.iter_fields(old)
        )
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(
            _keeps_scenarios(left, right, failed) for left, right in zip(old, new, strict=True)
        )
    return old == new


class ExecutedSuite:
    """Прив’язує повторну відповідь до методів і рядків останнього запуску."""

    def __init__(self, source: str, execution: dict):
        self.methods: dict[str, str] = {}
        self.failed: dict[str, list[int]] = {}
        self.originals: dict[str, ast.FunctionDef] = {}
        if not source or not execution.get("tests_run"):
            return
        lines = source.split("\n")
        for cls in ast.parse(source).body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "ExtensionTests":
                continue
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"):
                    self.methods[method.name] = (
                        "\n".join(lines[method.lineno - 1 : method.end_lineno]) + "\n"
                    )
                    self.originals[method.name] = method
        if self.methods and not execution.get("passed"):
            self.failed = {
                name: lines
                for name, lines in execution.get("failed_lines", {}).items()
                if name in self.methods
            }

    def instructions(self) -> dict:
        if not self.methods:
            return {}
        return {
            "retained": sorted(self.methods.keys() - self.failed.keys()),
            "failed_lines": self.failed,
            "instruction": (
                "Return only methods in failed_lines with the same names and bodies. "
                "Correct only the failing assertion. Keep actual values, inputs, calls, "
                "and all other statements unchanged. For approximate quantities use appropriate "
                "tolerance. Do not replace a failing case with another case."
                if self.failed
                else "Keep all executed methods. Return only new tests with unique names."
            ),
        }

    def verify(self, name: str, method: str) -> None:
        if name not in self.methods:
            return
        if name not in self.failed:
            raise BotError(f"QA: {name} вже збережено, його не можна замінювати.")
        replacement = ast.parse(textwrap.dedent(method)).body[0]
        if not isinstance(replacement, ast.FunctionDef) or not _keeps_scenarios(
            self.originals[name], replacement, self.failed[name]
        ):
            raise BotError(
                f"QA: {name} змінює покриття. Збережи входи й виклики, виправ лише очікування."
            )
