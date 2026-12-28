"""Independent precision probes for binary arithmetic tools."""

from pathlib import Path

import jsonschema

from t_bot.errors import BotError
from t_bot.sandbox import Sandbox


def addition_examples(manifest: dict) -> list[tuple[dict, int | float]]:
    schema = manifest["input_schema"]
    fields = schema.get("properties", {})
    result = manifest["output_schema"].get("properties", {}).get("result")
    if (
        len(fields) != 3
        or not isinstance(result, dict)
        or result.get("type") not in ("number", "integer")
    ):
        return []
    operands = [
        name
        for name, field in fields.items()
        if isinstance(field, dict) and field.get("type") in ("integer", "number")
    ]
    if len(operands) != 2:
        return []
    left, right = operands
    operator = next(key for key in fields if key not in operands)
    operations = fields[operator]
    if not isinstance(operations, dict) or not all(
        op in operations.get("enum", []) for op in ("+", "-", "*", "/")
    ):
        return []
    validator = jsonschema.validators.validator_for(schema)(schema)
    result_validator = jsonschema.validators.validator_for(manifest["output_schema"])(result)
    examples = []
    for a, b, expected in ((2**53, 1, 2**53 + 1), (0.1, 0.2, 0.3)):
        payload = {left: a, right: b, operator: "+"}
        if validator.is_valid(payload) and result_validator.is_valid(expected):
            examples.append((payload, expected))
    return examples


async def check_addition_precision(
    sandbox: Sandbox, manifest: dict, source: str, workspace: Path
) -> int:
    examples = addition_examples(manifest)
    for payload, expected in examples:
        result = await sandbox.execute(
            None,
            manifest,
            "invoke",
            payload,
            verified_source=source.encode(),
            validation_workspace=workspace,
            offline=True,
        )
        actual = result.get("result")
        if actual != expected:
            raise BotError(
                f"Втрата точності додавання для {payload}: очікується {expected}, "
                f"отримано {str(actual)[:100]}. Збережіть int без float(), "
                "для десяткових операндів використайте Decimal(str(value))."
            )
    return len(examples)
