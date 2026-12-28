"""Консервативні виправлення QA, підтверджені трасуванням і затвердженим контрактом."""

import ast
import math
from dataclasses import dataclass, field

import jsonschema

from t_bot.manifest import Manifest


def _same(left: ast.AST, right: ast.AST) -> bool:
    return ast.dump(left) == ast.dump(right)


def _assertion(statement: ast.stmt) -> ast.Call | None:
    if (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
    ):
        return call
    return None


def _literal(node: ast.AST) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return _UNKNOWN


_UNKNOWN = object()


def _equal_value(left: object, right: object) -> bool:
    if left is _UNKNOWN or right is _UNKNOWN:
        return False
    return type(left) is type(right) and jsonschema.Draft202012Validator({"const": right}).is_valid(
        left
    )


def is_entrypoint(call: ast.Call, name: str) -> bool:
    func = call.func
    return (isinstance(func, ast.Name) and func.id == name) or (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "extension"
        and func.attr == name
    )


def local_values(method: ast.FunctionDef, line: int) -> dict[str, ast.expr] | None:
    """Only resolve straight-line assignments before a top-level failing statement."""
    values: dict[str, ast.expr] = {}
    entrypoint_seen = False
    for statement in method.body:
        if statement.lineno == line:
            return values
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id not in values
                and target.id not in {"extension", "invoke", "build_agent", "self"}
                and not entrypoint_seen
            ):
                value = statement.value
                if _literal(_resolve(value, values)) is not _UNKNOWN:
                    values[target.id] = value
                    continue
                if (
                    not entrypoint_seen
                    and isinstance(value, ast.Call)
                    and any(is_entrypoint(value, name) for name in ("invoke", "build_agent"))
                ):
                    entrypoint_seen = True
                    values[target.id] = value
                    continue
        return None
    return None


def _resolve(node: ast.expr, values: dict[str, ast.expr]) -> ast.expr:
    seen = set()
    while isinstance(node, ast.Name) and node.id in values and node.id not in seen:
        seen.add(node.id)
        node = values[node.id]
    return node


def _tight_approximation(old: ast.Call, new: ast.Call) -> bool:
    if not _same(old.args[1], new.args[1]) or len(new.args) != 2:
        return False
    value = _literal(old.args[1])
    if type(value) is not float or not math.isfinite(value):
        return False
    if len(new.keywords) != 1:
        return False
    keyword = new.keywords[0]
    tolerance = _literal(keyword.value)
    limit = max(abs(value) * 1e-9, 1e-12)
    if keyword.arg == "places" and type(tolerance) is int and 0 <= tolerance <= 17:
        return 0.5 * 10 ** (-tolerance) <= limit
    if (
        keyword.arg == "delta"
        and isinstance(tolerance, (float, int))
        and not isinstance(tolerance, bool)
    ):
        return 0 <= tolerance <= limit
    return False


@dataclass
class RepairContract:
    entrypoint: str = "invoke"
    approved: dict = field(default_factory=dict)

    def _example_value(self, actual: ast.expr, values: dict[str, ast.expr]) -> object:
        actual = _resolve(actual, values)
        if isinstance(actual, ast.Subscript):
            container = self._example_value(actual.value, values)
            key = _literal(actual.slice)
            if isinstance(container, dict) and isinstance(key, str):
                return container.get(key, _UNKNOWN)
            if isinstance(container, list) and type(key) is int and 0 <= key < len(container):
                return container[key]
        if isinstance(actual, ast.Call) and self._is_example_call(actual, values):
            result = self.approved.get("example_result")
            return result if isinstance(result, dict) else _UNKNOWN
        return _UNKNOWN

    def _is_example_call(self, call: ast.Call, values: dict[str, ast.expr]) -> bool:
        return (
            self.entrypoint == "invoke"
            and is_entrypoint(call, self.entrypoint)
            and len(call.args) == 1
            and not call.keywords
            and _equal_value(
                _literal(_resolve(call.args[0], values)), self.approved.get("example", _UNKNOWN)
            )
        )

    def assertion(self, old: ast.stmt, new: ast.stmt, values: dict[str, ast.expr] | None) -> bool:
        before, after = _assertion(old), _assertion(new)
        if before is None or after is None or len(before.args) != 2 or len(after.args) < 2:
            return False
        assert isinstance(before.func, ast.Attribute) and isinstance(after.func, ast.Attribute)
        if before.func.attr != "assertEqual" or before.keywords:
            return False
        if not _same(before.args[0], after.args[0]):
            return False
        if after.func.attr == "assertAlmostEqual":
            return _tight_approximation(before, after)
        if after.func.attr != "assertEqual" or len(after.args) != 2 or after.keywords:
            return False
        # A changed expected value must be provable from the approved input/result pair,
        # never inferred from the current implementation or the failed test output.
        if values is None:
            return False
        expected = self._example_value(before.args[0], values)
        return _equal_value(_literal(after.args[1]), expected)

    def _valid_payload(self, payload: ast.expr, values: dict[str, ast.expr]) -> bool:
        value = _literal(_resolve(payload, values))
        schema = self.approved.get("input_schema")
        if not isinstance(value, dict) or not isinstance(schema, dict):
            return False
        try:
            schema = Manifest.validate_schema_references(schema)
            validator = jsonschema.validators.validator_for(schema)
            validator.check_schema(schema)
            return validator(schema).is_valid(value)
        except (ValueError, jsonschema.SchemaError):
            return False

    def call(self, old: ast.Call, new: ast.Call, values: dict[str, ast.expr] | None) -> bool:
        """Repair only a malformed entrypoint signature, never a valid input scenario."""
        if (
            values is None
            or not is_entrypoint(old, self.entrypoint)
            or not _same(old.func, new.func)
        ):
            return False
        arity = 1 if self.entrypoint == "invoke" else 2
        if len(new.args) != arity or new.keywords or len(old.args) == arity and not old.keywords:
            return False
        if self.entrypoint == "invoke":
            return self._tool_call(old, new, values)
        return self._agent_call(old, new, values)

    def _tool_call(self, old: ast.Call, new: ast.Call, values: dict[str, ast.expr]) -> bool:
        payload = new.args[0]
        if not self._valid_payload(payload, values):
            return False
        if old.keywords:
            return _preserves_keyword_payload(old, payload, values)
        if old.args:
            return _same(old.args[0], payload)
        return self._is_example_call(new, values)

    @staticmethod
    def _agent_call(old: ast.Call, new: ast.Call, values: dict[str, ast.expr]) -> bool:
        if old.keywords or not all(_same(a, b) for a, b in zip(old.args, new.args, strict=False)):
            return False
        return all(isinstance(_literal(_resolve(arg, values)), str) for arg in new.args)


def _preserves_keyword_payload(old: ast.Call, new: ast.expr, values: dict[str, ast.expr]) -> bool:
    if old.args or any(keyword.arg is None for keyword in old.keywords):
        return False
    fields = {keyword.arg: _literal(_resolve(keyword.value, values)) for keyword in old.keywords}
    if any(value is _UNKNOWN for value in fields.values()):
        return False
    payload = _literal(_resolve(new, values))
    return _equal_value(fields, payload) or (
        set(fields) == {"payload"} and _equal_value(fields["payload"], payload)
    )
