"""The PM-owned public tool interface, fixed for an approved specification."""

import copy

import jsonschema

from t_bot.errors import BotError
from t_bot.manifest import Manifest

MANIFEST_FIELDS = ("input_schema", "output_schema", "example")
TOOL_CONTRACT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "input_schema": {"type": "object", "description": "JSON Schema for invoke payload."},
        "output_schema": {"type": "object", "description": "JSON Schema for returned object."},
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
        if contract["example_result"] is not None:
            _validate_example(output_validator, contract["example_result"], "example_result")
        for name, value in fixed_tool_fields(developer_schema or {}).items():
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
