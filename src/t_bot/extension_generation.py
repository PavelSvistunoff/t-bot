"""Developer prompt and manifest contract for a single extension build."""

import json
from dataclasses import dataclass, replace

from t_bot.dependencies import package_name
from t_bot.errors import BotError
from t_bot.manifest import Manifest

TOOL_TEMPLATE = '''def invoke(payload: dict) -> dict:
    """Describe this operation and its returned fields."""
    return {"result": payload["text"].upper()}
'''
AGENT_TEMPLATE = """from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm


def build_agent(model: str, api_base: str) -> LlmAgent:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Expected a nonempty model")
    if not isinstance(api_base, str) or not api_base.strip():
        raise ValueError("Expected a nonempty api_base")
    return LlmAgent(
        name="EXTENSION_ID",
        description="Describe the role",
        instruction="Describe the task and expected answer",
        model=LiteLlm(model="ollama_chat/" + model, api_base=api_base),
    )
"""


_FIXED_MANIFEST_FIELDS = (
    "id",
    "kind",
    "version",
    "parent",
    "model",
    "entrypoint",
    "permission_policy",
)


@dataclass(frozen=True, slots=True)
class GenerationContract:
    base: Manifest
    overrides: dict
    producer: Manifest | None
    denied: frozenset[str] = frozenset()

    def restrict(self, denied: set[str]) -> "GenerationContract":
        if not denied:
            return self
        if self.base.kind != "tool":
            raise BotError(
                "Обмеження доступу підтримуються для Python-інструментів, не ADK-агентів."
            )
        denied_all = self.denied | denied
        allowed = [name for name in self.base.permissions if name not in denied_all]
        overrides = dict(self.overrides)
        if "permissions" in overrides or denied_all == {"workspace", "network"}:
            overrides["permissions"] = allowed
        return replace(
            self,
            base=self.base.model_copy(update={"permissions": allowed}),
            overrides=overrides,
            denied=denied_all,
        )

    def with_explicit_schemas(self, fields: dict) -> "GenerationContract":
        if not fields:
            return self
        if self.base.kind != "tool":
            raise BotError("Явні схеми invoke підтримуються лише для Python-інструментів.")
        for name, schema in fields.items():
            if name in self.overrides and self.overrides[name] != schema:
                raise BotError(f"Явна {name} суперечить фіксованому контракту викликача.")
        return replace(
            self, base=self.base.model_copy(update=fields), overrides={**self.overrides, **fields}
        )

    @classmethod
    def prepare(
        cls,
        base: Manifest,
        producer: Manifest | None,
        *,
        fixed_permissions: bool,
        fixed_dependencies: bool,
    ) -> "GenerationContract":
        overrides: dict = {"permission_policy": base.permission_policy}
        if fixed_permissions:
            overrides["permissions"] = base.permissions
        if producer is not None:
            properties = producer.output_schema.get("properties", {})
            if "char_frequency" in properties:
                input_fields = {
                    "input_schema": {
                        "type": "object",
                        "properties": {"char_frequency": properties["char_frequency"]},
                        "required": ["char_frequency"],
                        "additionalProperties": True,
                    },
                    "example": {"char_frequency": {"а": 3, "б": 2, "в": 1}},
                }
                base = base.model_copy(update=input_fields)
                overrides.update(input_fields)
        if fixed_dependencies:
            # An explicit empty list is also a caller decision, not a model default.
            overrides["dependencies"] = base.dependencies
        return cls(base, overrides, producer)

    @property
    def input_from(self) -> str:
        return self.producer.id if self.producer is not None else ""

    def composition(self, consumer_id: str) -> dict | None:
        if (
            self.producer is None
            or "char_frequency" not in self.producer.output_schema.get("properties", {})
            or "char_frequency" not in self.base.input_schema.get("properties", {})
        ):
            return None
        return {
            "producer": self.input_from,
            "consumer": consumer_id,
            "input_field": "char_frequency",
            "delivery_tool": "send_file",
        }

    def schema(self) -> dict:
        manifest_schema = Manifest.model_json_schema()
        fixed_fields = {
            **{name: getattr(self.base, name) for name in _FIXED_MANIFEST_FIELDS},
            **self.overrides,
        }
        manifest_schema["properties"].update(
            {name: {"const": value} for name, value in fixed_fields.items()}
        )
        if self.denied and "permissions" not in self.overrides:
            manifest_schema["properties"]["permissions"]["items"] = {
                "enum": [name for name in ("workspace", "network") if name not in self.denied]
            }
        return {
            "type": "object",
            "properties": {"source": {"type": "string"}, "manifest": manifest_schema},
            "required": ["source", "manifest"],
            "additionalProperties": False,
        }

    def validate_manifest(self, proposal: dict) -> Manifest:
        """Parse the proposal and reject changes to the extension's identity."""
        pins = proposal.get("dependencies")
        if (
            self.base.kind != "tool"
            and "dependencies" not in self.overrides
            and isinstance(pins, list)
        ):
            # Reuse host factory types even when the generator suggests a second ADK.
            extras = [
                pin
                for pin in pins
                if not isinstance(pin, str) or package_name(pin) not in {"google-adk", "litellm"}
            ]
            proposal = {**proposal, "dependencies": extras}
        if self.base.permission_policy == "enforced" and "permissions" not in proposal:
            proposal = {**proposal, "permissions": []}
        candidate = Manifest.model_validate(proposal)
        if self.denied.intersection(candidate.permissions):
            raise BotError("Developer запросив явно заборонений дозвіл.")
        if any(
            getattr(candidate, name) != getattr(self.base, name) for name in _FIXED_MANIFEST_FIELDS
        ):
            raise BotError("Генератор змінив обов’язкові поля маніфесту.")
        return candidate

    def _producer_context(self) -> str:
        if self.producer is None:
            return ""
        context = (
            "This tool consumes the output of existing tool " + self.producer.id + ". "
            "Do NOT recount the input file or import another extension's code. "
            "Receive its result as payload. The host agent calls the producer first and then "
            "passes its output to this tool. Producer output schema: "
            + json.dumps(self.producer.output_schema)
            + ". "
        )
        if self.composition(self.base.id):
            context += (
                "Use payload['char_frequency'] as the existing frequency data. "
                "Do not read the original file. Plot letters only (character.isalpha()). "
                "Save the chart in FILESYSTEM_ROOT and return its relative path. "
                "For matplotlib use the Agg backend and set MPLCONFIGDIR under TMPDIR. "
            )
        return context

    def _permission_context(self) -> str:
        if self.base.permission_policy == "legacy":
            return "Agent factories are isolated; runtime ADK tools are host-controlled. "
        fixed = "permissions" in self.overrides
        return (
            "Tool permissions are enforced by the host sandbox. Declare only the necessary "
            "workspace and network permissions; [] means no persistent user workspace or network. "
            + (f"Fixed permissions: {self.base.permissions}. Do not change them. " if fixed else "")
            + (
                f"Prohibited permissions: {sorted(self.denied)}. Never grant them. "
                if self.denied
                else ""
            )
        )

    def prompt(
        self, request: str, allowed_dependencies: set[str], *, approved: bool = False
    ) -> str:
        base = self.base
        if approved:
            base = base.model_copy(update={"description": request, "example_usage": request})
        template = (
            TOOL_TEMPLATE
            if self.base.kind == "tool"
            else AGENT_TEMPLATE.replace("EXTENSION_ID", self.base.id)
        )
        dependency_policy = (
            f"Allowed pinned packages: {sorted(allowed_dependencies)}. "
            if allowed_dependencies
            else "Any package is allowed; pin every dependency as package==version. "
        )
        explicit_dependencies = (
            f"Required dependencies are fixed by the caller: {self.base.dependencies}. "
            "Do not remove, replace or add packages; use these libraries in the source. "
            if "dependencies" in self.overrides
            else "Declare every third-party import in manifest.dependencies with exact versions. "
        )
        return (
            "Generate a Python extension. Return ONE JSON object with keys source and manifest. "
            "No Markdown. manifest must follow this base; you may change ONLY description, "
            "input_schema, output_schema, example, example_usage, dependencies, permissions. "
            "Tools: invoke(payload: dict) -> dict, docstring required; input_schema JSON Schema "
            "and example must be valid and safe to run during validation. "
            "Agents: build_agent(model: str, api_base: str) returns LlmAgent with LiteLlm "
            "ollama_chat/model. Only name, description, instruction, model constructor fields. "
            "No callbacks, sub_agents or tools in source; relationships are supplied by manifest. "
            "Host files outside the permitted workspace are forbidden. "
            + self._permission_context()
            + "Always set a finite HTTP timeout and handle failures explicitly; never report fake "
            "zero measurements as successful data. Use the real API field names. "
            "With workspace permission, FILESYSTEM_ROOT refers to the persistent user workspace; "
            "otherwise it is a disposable empty directory. It is the working directory. "
            "os.environ['FILESYSTEM_ROOT'] provides its absolute path. Do not prefix relative "
            "file paths with workspace/; paths are relative to FILESYSTEM_ROOT itself. "
            "Save returned images in FILESYSTEM_ROOT with unique filenames; return their relative "
            "file_path. TMPDIR is deleted after each call and is never a deliverable location. "
            "Random image features must affect rendered pixels, not just filenames. "
            "Keep canvas dimensions separate from head/feature geometry. "
            "Use TMPDIR for temporary files. Validation runs the example: "
            "keep it safe and avoid modifying existing user files. "
            "Standard-library modules (math, json, typing, sys, pathlib) are already built in; "
            "never add them to pip dependencies. For SymPy use is_real/is_finite; "
            "Float has no is_nan attribute. Parse untrusted expressions via whitelisted AST "
            "constructors, not sympify/parse_expr on arbitrary strings. "
            "No dependencies unless explicitly needed; "
            f"{dependency_policy}{explicit_dependencies}{self._producer_context()}"
            f"Base manifest: {base.model_dump_json()}. Template:\n{template}\n"
            f"User request: {request}"
        )
