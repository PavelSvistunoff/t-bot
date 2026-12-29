"""The PM-owned public tool interface, fixed for an approved specification."""

import copy
import json
import math
import re

import jsonschema

from t_bot.errors import BotError
from t_bot.manifest import Manifest
from t_bot.qa_expectations import math_semantics, python_math_task, reference_math

MANIFEST_FIELDS = ("input_schema", "output_schema", "example")
TOOL_CONTRACT_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "input_schema": {
            "type": "object",
            "required": ["type"],
            "properties": {"type": {"const": "object"}},
            "description": "JSON Schema for invoke payload; not shorthand field/type mapping.",
        },
        "output_schema": {
            "type": "object",
            "required": ["type"],
            "properties": {"type": {"const": "object"}},
            "description": "JSON Schema for returned object; define distinct success/error shapes.",
        },
        "example": {
            "type": "object",
            "description": "Direct invoke argument object, without an input/output wrapper.",
        },
        "example_result": {
            "type": ["object", "null"],
            "description": "Only the expected returned object; null for nondeterministic results.",
        },
        "success_behavior": {"type": "string", "minLength": 1, "maxLength": 2000},
        "error_behavior": {"type": "string", "minLength": 1, "maxLength": 2000},
    },
    "required": [*MANIFEST_FIELDS, "example_result", "success_behavior", "error_behavior"],
}


def _tool_validator(schema: dict):
    # Never resolve arbitrary external schema references while interpreting a model reply.
    if not isinstance(schema, dict):
        raise ValueError("Tool schema must be an object")
    schema = Manifest.validate_schema_references(schema)
    validator = jsonschema.validators.validator_for(schema)
    validator.check_schema(schema)
    if schema.get("type") != "object":
        raise ValueError("Tool schema must describe an object")
    return validator(schema)


_SCHEMA_HEADING = re.compile(
    r"(?im)^\s*(?:[-#]+[ \t]+)?\*{0,2}(input|output)[ \t]+schema[ \t]*:"
    r"\*{0,2}[ \t]*"
)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def explicit_tool_schemas(*requests: str) -> dict:
    """Read formal JSON Schema declarations verbatim; ignore informal field shorthand."""
    fields: dict = {}
    for request in requests:
        for match in _SCHEMA_HEADING.finditer(request):
            tail = request[match.end() :].lstrip()
            tail = re.sub(r"^```(?:json)?[ \t]*\n", "", tail, count=1, flags=re.I)
            if not tail.startswith("{"):
                continue
            try:
                schema, _ = json.JSONDecoder(object_pairs_hook=_unique_json_object).raw_decode(tail)
            except (ValueError, RecursionError) as exc:
                raise BotError("Явна декларація схеми має некоректний JSON.") from exc
            if not isinstance(schema, dict) or "type" not in schema:
                continue
            try:
                _tool_validator(schema)
            except (ValueError, jsonschema.SchemaError) as exc:
                raise BotError(f"Некоректна явна JSON Schema: {str(exc)[:500]}") from exc
            field = match.group(1).casefold() + "_schema"
            if field in fields and not _same_json_value(fields[field], schema):
                raise BotError(f"Суперечливі явні декларації {field}.")
            fields[field] = schema
    return fields


def _check_nonempty_example_schema(schema: dict, value: object, name: str) -> None:
    """An unconstrained object must be an explicit decision, not a truncated PM schema."""
    declared = any(
        schema.get(field)
        for field in (
            "properties",
            "patternProperties",
            "oneOf",
            "anyOf",
            "allOf",
            "dependentSchemas",
        )
    )
    dynamic = any(
        field in schema
        for field in (
            "additionalProperties",
            "unevaluatedProperties",
            "if",
            "propertyNames",
        )
    )
    if isinstance(value, dict) and value and not (declared or dynamic):
        raise ValueError(
            f"{name} has named example fields but no declared properties or dynamic policy"
        )


def _validate_example(validator, value: object, field: str) -> None:
    try:
        validator.validate(value)
    except jsonschema.ValidationError as exc:
        raise ValueError(
            f"{field}: {exc.message}. example must contain only the input payload; "
            "example_result must contain only the expected returned object."
        ) from exc


def _same_json_value(expected: object, actual: object) -> bool:
    # JSON Schema treats 1 and 1.0 as equal, but does not confuse True with 1.
    return jsonschema.Draft202012Validator({"const": expected}).is_valid(actual)


def fixed_tool_fields(developer_schema: dict) -> dict:
    fields = developer_schema.get("properties", {}).get("manifest", {}).get("properties", {})
    return {
        name: fields[name]["const"] for name in MANIFEST_FIELDS if "const" in fields.get(name, {})
    }


def normalize_pm_example(specification: dict) -> dict:
    """Unpack an unambiguous model-provided pair before approval, never change schemas."""
    contract = specification.get("tool_contract")
    if not isinstance(contract, dict):
        return specification
    wrapped = contract.get("example")
    if not isinstance(wrapped, dict) or set(wrapped) != {"input", "output"}:
        return specification
    if not all(isinstance(contract.get(name), dict) for name in ("input_schema", "output_schema")):
        return specification

    input_validator = _tool_validator(contract["input_schema"])
    if input_validator.is_valid(wrapped):
        # input/output may be legitimate field names, not a formatting mistake.
        return specification
    _validate_example(input_validator, wrapped["input"], "example.input")
    output = wrapped["output"]
    if output is not None:
        _validate_example(_tool_validator(contract["output_schema"]), output, "example.output")
    if "example_result" in contract and not _same_json_value(contract["example_result"], output):
        raise ValueError(
            "example.output conflicts with example_result. "
            "Return one consistent expected result (or null for a nondeterministic tool)."
        )
    normalized = {
        **contract,
        "example": wrapped["input"],
        "example_result": contract.get("example_result", output),
    }
    validate_tool_contract(normalized)
    return {**specification, "tool_contract": normalized}


def validate_tool_contract(contract: dict, developer_schema: dict | None = None) -> None:
    """Reject invalid schemas, examples and conflicts with caller-owned fields."""
    try:
        jsonschema.validate(contract, TOOL_CONTRACT_SCHEMA)
        input_validator = _tool_validator(contract["input_schema"])
        output_validator = _tool_validator(contract["output_schema"])
        _validate_example(input_validator, contract["example"], "example")
        fixed = fixed_tool_fields(developer_schema or {})
        if "input_schema" not in fixed:
            _check_nonempty_example_schema(
                contract["input_schema"], contract["example"], "input_schema"
            )
        if contract["example_result"] is not None:
            _validate_example(output_validator, contract["example_result"], "example_result")
            if "output_schema" not in fixed:
                _check_nonempty_example_schema(
                    contract["output_schema"], contract["example_result"], "output_schema"
                )
        for name, value in fixed.items():
            if not _same_json_value(value, contract[name]):
                raise ValueError(f"{name} differs from the caller-owned contract")
    except (ValueError, jsonschema.ValidationError, jsonschema.SchemaError) as exc:
        raise BotError(f"Некоректний публічний контракт ТЗ: {str(exc)[:600]}") from exc


def bind_tool_schema(schema: dict, specification: dict) -> dict:
    """Give the Developer's structured generation the exact approved interface."""
    contract = specification.get("tool_contract")
    if contract is None:
        return schema
    validate_tool_contract(contract, schema)
    result = copy.deepcopy(schema)
    manifest = result.get("properties", {}).get("manifest")
    if manifest is not None:
        manifest.setdefault("properties", {}).update(
            {name: {"const": contract[name]} for name in MANIFEST_FIELDS}
        )
    return result


class ContractMismatch(BotError):
    """A Developer proposal changed an approved public interface."""


def check_candidate_contract(specification: dict, candidate: dict) -> None:
    contract = specification.get("tool_contract")
    if contract is None:
        return
    manifest = candidate.get("manifest", {})
    changed = [
        name for name in MANIFEST_FIELDS if not _same_json_value(contract[name], manifest.get(name))
    ]
    if changed:
        raise ContractMismatch("Developer змінив погоджений контракт: " + ", ".join(changed))


def validate_math_contract_example(request: str, contract: dict) -> None:
    """Reject a wrong independently computable expected result before owner approval."""
    if not python_math_task(request) or math_semantics(request) != "math":
        return
    payload = contract.get("example", {})
    expected = contract.get("example_result")
    if len(payload) != 1 or not isinstance(expected, dict):
        return
    expression = next(iter(payload.values()))
    actual = expected.get("result")
    if (
        not isinstance(expression, str)
        or not isinstance(actual, int | float)
        or isinstance(actual, bool)
    ):
        return
    reference = reference_math(expression)
    if reference is None:
        return
    try:
        matches = math.isclose(actual, reference, rel_tol=1e-9, abs_tol=1e-9)
    except OverflowError:
        matches = actual == reference
    if not matches:
        raise BotError(
            f"PM: example_result для {expression!r} має бути {reference}, а не {actual}."
        )


_FIELD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 100},
        "type": {"enum": ["string", "number", "integer", "boolean", "array", "object", "null"]},
        "required": {"type": "boolean"},
        "schema": {"type": "object"},
    },
    "required": ["name", "type", "required"],
}
COMPACT_CONTRACT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "input_fields": {"type": "array", "maxItems": 64, "items": _FIELD_SCHEMA},
        "output_fields": {"type": "array", "maxItems": 64, "items": _FIELD_SCHEMA},
        "allow_extra_input": {"type": "boolean"},
        "allow_extra_output": {"type": "boolean"},
        "output_cases": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 1, "maxLength": 100},
            },
        },
        **{
            key: TOOL_CONTRACT_SCHEMA["properties"][key]
            for key in ("example", "example_result", "success_behavior", "error_behavior")
        },
    },
    "required": [
        "input_fields",
        "output_fields",
        "allow_extra_input",
        "allow_extra_output",
        "example",
        "example_result",
        "success_behavior",
        "error_behavior",
    ],
}


def _compile_fields(fields: list[dict], allow_extra: bool) -> dict:
    properties: dict[str, dict] = {}
    required = []
    for field in fields:
        name = field["name"]
        if name in properties:
            raise BotError(f"PM: duplicated interface field {name!r}.")
        schema = field.get("schema", {})
        if "type" in schema and schema["type"] != field["type"]:
            raise BotError(f"PM: conflicting type for field {name!r}.")
        properties[name] = {**schema, "type": field["type"]}
        if field["required"]:
            required.append(name)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": allow_extra,
    }


def compile_compact_contract(proposal: dict, developer_schema: dict | None = None) -> dict:
    """Compile only explicit field declarations; complex contracts can use the full schema path."""
    try:
        jsonschema.validate(proposal, COMPACT_CONTRACT_SCHEMA)
        input_schema = _compile_fields(proposal["input_fields"], proposal["allow_extra_input"])
        output_schema = _compile_fields(proposal["output_fields"], proposal["allow_extra_output"])
        cases = proposal.get("output_cases", [])
        if cases:
            names = set(output_schema["properties"])
            if any(not set(case) <= names for case in cases):
                raise BotError("PM: output_cases references undeclared fields.")
            alternatives = [frozenset(case) for case in cases]
            if any(
                first <= second
                for i, first in enumerate(alternatives)
                for j, second in enumerate(alternatives)
                if i != j
            ):
                raise BotError("PM: output_cases must be distinct non-overlapping requirements.")
            output_schema["oneOf"] = [{"required": case} for case in cases]
        contract = {
            "input_schema": input_schema,
            "output_schema": output_schema,
            **{
                key: proposal[key]
                for key in ("example", "example_result", "success_behavior", "error_behavior")
            },
        }
        validate_tool_contract(contract, developer_schema)
        return contract
    except (jsonschema.ValidationError, ValueError) as exc:
        raise BotError(f"PM: некоректний компактний контракт: {str(exc)[:500]}") from exc
