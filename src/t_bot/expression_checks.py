"""Independent, bounded conformance probes for explicitly requested math expressions."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import jsonschema

from t_bot.errors import BotError
from t_bot.qa_expectations import math_semantics, python_math_task, reference_math
from t_bot.sandbox import Sandbox

# Probe only capabilities explicitly listed in a positive statement, not names in
# examples, prose, forbidden-feature lists or unrelated tool descriptions.
_CAPABILITY = re.compile(
    r"\b(?:supports?|supported|includes?|allow(?:s|ed)?|implements?|"
    r"arithmet(?:ic|ical)|operations?|operators?|functions?|constants?|"
    r"підтрим\w*|арифметич\w*|операці\w*|оператор\w*|функці\w*|констант\w*)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:no|not|never|without|except|unsupported|forbid\w*|exclud\w*|disallow\w*|"
    r"не|без|крім|заборон\w*|виключ\w*)\b",
    re.IGNORECASE,
)
_FEATURE_PROBES = {
    "+": ("2+3",),
    "-": ("7-4", "-3-2"),
    "*": ("2*3",),
    "/": ("8/4",),
    "**": ("2**3",),
    "sqrt": ("sqrt(16)",),
    "sin": ("sin(0.5)",),
    "cos": ("cos(0.5)",),
    "tan": ("tan(0.5)",),
    "log": ("log(2)",),
    "log10": ("log10(100)",),
    "exp": ("exp(1)",),
    "abs": ("abs(-2)",),
    "pi": ("pi",),
    "e": ("e",),
}
_ERROR_REQUEST = re.compile(
    r"(?:\berrors?\b|\binvalid\b|\bundefined\b|помил\w*|некорект\w*|невизнач\w*)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ExpressionProbe:
    feature: str
    expression: str
    expected: int | float | None


def _feature_tokens(clause: str) -> set[str]:
    clause = re.sub(r"\be\.g\.", "", clause.casefold())
    tokens = re.findall(r"(?<![\w*])(?:\*\*|[+*/-])(?![\w*])|\b[a-z0-9_]+\b", clause)
    return set(tokens) & _FEATURE_PROBES.keys()


def _feature_list(request: str) -> set[str]:
    features: set[str] = set()
    excluded: set[str] = set()
    for line in request.splitlines():
        line = re.sub(r"^\s*[-*]\s+", "", line)
        for clause in line.split(";"):
            if _NEGATION.search(clause):
                excluded.update(_feature_tokens(clause))
                continue
            match = _CAPABILITY.search(clause)
            if match is not None:
                content = clause[match.end() :].strip().lstrip("*:")
                features.update(_feature_tokens(content))
    return features - excluded


def _has_type(field: object, types: set[str]) -> bool:
    if not isinstance(field, dict):
        return False
    declared = field.get("type")
    return (
        declared in types
        if isinstance(declared, str)
        else bool(isinstance(declared, list) and types.intersection(declared))
    )


def _expression_fields(manifest: dict) -> tuple[str, str, str | None] | None:
    inputs = manifest.get("input_schema", {}).get("properties", {})
    outputs = manifest.get("output_schema", {}).get("properties", {})
    if len(inputs) != 1:
        return None
    input_name, field = next(iter(inputs.items()))
    if not _has_type(field, {"string"}):
        return None
    numeric = [name for name, value in outputs.items() if _has_type(value, {"number"})]
    if len(numeric) != 1:
        return None
    error_name = "error" if _has_type(outputs.get("error"), {"string"}) else None
    example = manifest.get("example", {}).get(input_name)
    if not isinstance(example, str) or reference_math(example) is None:
        return None
    return input_name, numeric[0], error_name


def _error_probes(features: set[str]) -> list[ExpressionProbe]:
    checks = [
        ExpressionProbe("invalid syntax", "1+*2", None),
        ExpressionProbe("unknown function", "unknown_function(1)", None),
        ExpressionProbe("non-numeric expression", "True", None),
    ]
    if "/" in features:
        checks.append(ExpressionProbe("division by zero", "8/0", None))
    if "sqrt" in features:
        checks.append(ExpressionProbe("sqrt domain", "sqrt(-1)", None))
    if "log" in features:
        checks.append(ExpressionProbe("log domain", "log(0)", None))
    return checks


def expression_probes(request: str, manifest: dict) -> list[ExpressionProbe]:
    """Derive probes from explicit Python math features and a compatible public schema."""
    if not python_math_task(request) or math_semantics(request, manifest) != "math":
        return []
    fields = _expression_fields(manifest)
    features = _feature_list(request)
    if fields is None or not features:
        return []
    input_name, _, error_name = fields
    schema = manifest["input_schema"]
    validator = jsonschema.validators.validator_for(schema)(schema)
    checks = [
        ExpressionProbe(feature, expression, reference_math(expression))
        for feature, expressions in _FEATURE_PROBES.items()
        if feature in features
        for expression in expressions
    ]
    if error_name and _ERROR_REQUEST.search(request):
        checks.extend(_error_probes(features))
    return [probe for probe in checks if validator.is_valid({input_name: probe.expression})]


def _matches(result: dict, probe: ExpressionProbe, numeric: str, error: str | None) -> bool:
    actual = result.get(numeric)
    reported_error = result.get(error) if error else None
    if probe.expected is None:
        return isinstance(reported_error, str) and bool(reported_error.strip()) and actual is None
    if reported_error or not isinstance(actual, int | float) or isinstance(actual, bool):
        return False
    try:
        return math.isfinite(actual) and math.isclose(
            actual, probe.expected, rel_tol=1e-9, abs_tol=1e-9
        )
    except OverflowError:
        return False


# Recognize plain lists only; a compound security or precision requirement must
# still be evaluated by QA rather than claimed covered by simple numeric probes.
_FEATURE_WORDS = set(_FEATURE_PROBES) | {
    "and",
    "or",
    "addition",
    "subtraction",
    "multiplication",
    "division",
    "power",
    "exponentiation",
    "додавання",
    "віднімання",
    "множення",
    "ділення",
    "піднесення",
    "до",
    "степеня",
    "та",
    "і",
    "або",
    "й",
}


def _plain_feature_criterion(criterion: str) -> set[str]:
    heading, separator, listing = criterion.partition(":")
    if not separator or not _CAPABILITY.search(heading) or _NEGATION.search(criterion):
        return set()
    words = set(re.findall(r"\w+", listing.casefold()))
    if words - _FEATURE_WORDS:
        return set()
    return _feature_list(criterion)


def expression_coverage(criteria: dict[str, str], candidate: dict) -> dict[str, dict]:
    """Provide truthful QA evidence IDs for simple feature lists independently exercised."""
    probes = candidate.get("smoke_result", {}).get("expression_checks", [])
    verified = {probe["feature"] for probe in probes if probe.get("passed") is True}
    coverage = {}
    for key, criterion in criteria.items():
        features = _plain_feature_criterion(criterion)
        if features and features <= verified:
            expressions = [probe["expression"] for probe in probes if probe["feature"] in features]
            coverage[key] = {
                "test": f"host.expression_checks.{key}",
                "reason": "Executed sandbox samples: " + ", ".join(expressions),
            }
    return coverage


async def check_expression_conformance(
    sandbox: Sandbox, request: str, manifest: dict, source: str, workspace: Path
) -> list[dict]:
    """Run actual candidate code with offline isolated calls; trust neither QA prose nor tests."""
    probes = expression_probes(request, manifest)
    if not probes:
        return []
    fields = _expression_fields(manifest)
    assert fields is not None  # Expression probes are enabled only for this public contract.
    input_name, numeric, error = fields
    results = []
    for probe in probes:
        expected = probe.expected if probe.expected is not None else "descriptive error"
        diagnostic = (
            f"Незалежна перевірка ({probe.feature}): {probe.expression!r}; очікується {expected}."
        )
        hint = (
            " Python bool is a subclass of int; reject bool explicitly before conversion "
            "and return only the approved error shape."
            if probe.expression == "True" and probe.expected is None
            else ""
        )
        try:
            result = await sandbox.execute(
                None,
                manifest,
                "invoke",
                {input_name: probe.expression},
                verified_source=source.encode(),
                validation_workspace=workspace,
                offline=True,
            )
        except BotError as exc:
            raise BotError(
                f"{diagnostic} Ізольований виклик не пройшов: {str(exc)[-700:]}{hint}"
            ) from exc
        if not _matches(result, probe, numeric, error):
            raise BotError(
                f"{diagnostic} Отримано {str(result)[:300]}.{hint} "
                "Виправте реалізацію, не змінюйте погоджені вимоги."
            )
        results.append(
            {
                "feature": probe.feature,
                "expression": probe.expression,
                "expected": probe.expected,
                "passed": True,
            }
        )
    return results
