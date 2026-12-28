"""Захист уже виконаних сценаріїв під час повторної генерації QA."""

import ast
import textwrap
from dataclasses import dataclass

from t_bot.errors import BotError, QaRepairConflict
from t_bot.qa_repair import RepairContract, is_entrypoint, local_values


@dataclass
class MethodRepair:
    method: ast.FunctionDef
    failed: list[int]
    call_errors: list[int]
    contract: RepairContract

    def keeps(self, old: object, new: object) -> bool:
        if isinstance(old, ast.stmt) and isinstance(new, ast.stmt) and old.lineno in self.failed:
            if self.contract.assertion(old, new, local_values(self.method, old.lineno)):
                return True
        if isinstance(old, ast.Call) and isinstance(new, ast.Call) and self._call_site(old):
            if self.contract.call(old, new, local_values(self.method, old.lineno)):
                return True
        if type(old) is not type(new):
            return False
        if isinstance(old, ast.AST) and isinstance(new, ast.AST):
            return all(
                self.keeps(value, getattr(new, name, None)) for name, value in ast.iter_fields(old)
            )
        if isinstance(old, list) and isinstance(new, list):
            return len(old) == len(new) and all(
                self.keeps(left, right) for left, right in zip(old, new, strict=True)
            )
        return old == new

    def _call_site(self, call: ast.Call) -> bool:
        if call.lineno not in self.call_errors:
            return False
        return (
            sum(
                isinstance(node, ast.Call)
                and node.lineno == call.lineno
                and is_entrypoint(node, self.contract.entrypoint)
                for node in ast.walk(self.method)
            )
            == 1
        )


class ExecutedSuite:
    """Прив’язує повторну відповідь до методів і рядків останнього запуску."""

    def __init__(self, source: str, execution: dict, contract: RepairContract | None = None):
        self.methods: dict[str, str] = {}
        self.failed: dict[str, list[int]] = {}
        self.originals: dict[str, ast.FunctionDef] = {}
        self.contract = contract or RepairContract()
        self.call_errors = execution.get("qa_call_errors", {})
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
            "qa_call_errors": self.call_errors,
            "instruction": (
                "Return only methods in failed_lines with the same names and bodies. "
                "Keep the assertion predicate and expected value. Only exact numeric equality "
                "may become a tightly bounded approximate comparison; change expected values "
                "only to match the approved deterministic example. At qa_call_errors, correct "
                "only a malformed public call signature using the approved input contract. "
                "All other statements and passing methods must stay unchanged."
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
        original = self.originals[name]
        repair = MethodRepair(
            original, self.failed[name], self.call_errors.get(name, []), self.contract
        )
        if not isinstance(replacement, ast.FunctionDef) or not repair.keeps(original, replacement):
            raise QaRepairConflict(
                f"QA: {name} змінює покриття. Не послаблюй assertions; "
                "виправ лише підтверджений дефект тесту."
            )
