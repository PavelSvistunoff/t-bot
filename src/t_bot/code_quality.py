"""Shared development criteria and locally verifiable review signals."""

import ast
from copy import deepcopy
from typing import TypedDict

QUALITY_RULES = (
    "Clean Code: focused responsibilities, meaningful names, explicit contracts, "
    "safe resource lifetime, concrete error handling. Explain a concrete consequence; "
    "stylistic preferences alone do not block activation. "
    "KISS and YAGNI: choose the simplest solution meeting the current spec. "
    "Prefer standard-library functions when sufficient. Avoid unused imports, empty "
    "constructors, stateless wrappers and exception hierarchies without distinct handling. "
    "Preserve exact integers; avoid lossy float conversions. For exact decimal arithmetic "
    "use Decimal from decimal strings and preserve the requested JSON type. "
    "Use tolerances only when the specification permits approximation."
)


class ReviewSignal(TypedDict):
    line: int
    check: str


def review_signals(source: str) -> list[ReviewSignal]:
    """Point Reviewer to potential defects without treating syntax alone as a defect."""
    signals: list[ReviewSignal] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                signals.append({"line": node.lineno, "check": "empty constructor"})
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "float" and node.args:
                signals.append({"line": node.lineno, "check": "possible loss of numeric precision"})
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None or isinstance(node.type, ast.Name) and node.type.id == "Exception":
                signals.append(
                    {"line": node.lineno, "check": "possible masking of unrelated errors"}
                )
    return sorted(signals, key=lambda signal: signal["line"])[:20]


def qa_criteria(spec: dict) -> dict[str, str]:
    criteria = {
        f"{prefix}{index}": text
        for field, prefix in (("requirements", "R"), ("acceptance_criteria", "A"))
        for index, text in enumerate(spec[field], 1)
    }
    if "tool_contract" in spec:
        contract = spec["tool_contract"]
        criteria["C1"] = contract["success_behavior"]
        criteria["C2"] = contract["error_behavior"]
    return criteria


def coverage_schema(base: dict, criteria: dict, test_ids: list[str]) -> dict:
    """Restrict evidence to tests discovered in a successfully executed suite."""
    schema = deepcopy(base)
    schema["properties"]["requirement_checks"] = {
        "type": "object",
        "additionalProperties": False,
        "required": list(criteria),
        "properties": {
            key: {
                "type": "object",
                "required": ["test", "reason"],
                "properties": {
                    "test": {"enum": [*test_ids, "uncovered"]},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 500},
                },
            }
            for key in criteria
        },
    }
    schema["required"].append("requirement_checks")
    return schema
