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
        **{name: {"type": "object"} for name in MANIFEST_FIELDS},
        "example_result": {"type": ["object", "null"]},
        "success_behavior": {"type": "string", "minLength": 1, "maxLength": 2000},
        "error_behavior": {"type": "string", "minLength": 1, "maxLength": 2000},
    },
    "required": [*MANIFEST_FIELDS, "example_result", "success_behavior", "error_behavior"],
}


def validate_tool_contract(contract: dict, developer_schema: dict | None = None) -> None:
    """Reject invalid schemas, examples and conflicts with caller-owned fields."""
    try:
        jsonschema.validate(contract, TOOL_CONTRACT_SCHEMA)
        for name in ("input_schema", "output_schema"):
            schema = Manifest.validate_schema_references(contract[name])
            jsonschema.validators.validator_for(schema).check_schema(schema)
            if schema.get("type") != "object":
                raise ValueError(f"{name} must describe an object")
        jsonschema.validate(contract["example"], contract["input_schema"])
        if contract["example_result"] is not None:
            jsonschema.validate(contract["example_result"], contract["output_schema"])
        fixed = (developer_schema or {}).get("properties", {}).get("manifest", {})
        for name in MANIFEST_FIELDS:
            field = fixed.get("properties", {}).get(name, {})
            if "const" in field and contract[name] != field["const"]:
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
    changed = [name for name in MANIFEST_FIELDS if manifest.get(name) != contract[name]]
    if changed:
        raise ContractMismatch("Developer змінив погоджений контракт: " + ", ".join(changed))
