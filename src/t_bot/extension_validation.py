"""Validate extension contracts and run isolated candidate checks."""

import ast
import asyncio
import tempfile
from pathlib import Path

import jsonschema

from t_bot.arithmetic_checks import check_addition_precision
from t_bot.candidate_validation import verify_explicit_execution_restrictions, verify_smoke_result
from t_bot.errors import BotError, ManifestValidationError
from t_bot.expression_checks import check_expression_conformance
from t_bot.extension_files import write_file
from t_bot.extension_generation import GenerationContract
from t_bot.image_quality import IMAGE_SUFFIXES, image_contract, random_image_request
from t_bot.manifest import Manifest
from t_bot.qa_expectations import math_expressions, math_semantics
from t_bot.qa_suite import MAX_TEST_BYTES
from t_bot.sandbox import Sandbox


class ExtensionValidation:
    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox

    async def validate_source(
        self,
        manifest: Manifest,
        source: str,
        directory: Path,
        *,
        validation_workspace: Path | None = None,
    ) -> dict:
        if len(source.encode()) > 64000:
            raise BotError("Код розширення завеликий.")
        try:
            tree = ast.parse(source)
            if not any(
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and node.name == manifest.entrypoint
                for node in tree.body
            ):
                raise ValueError("Entrypoint must be a top-level function")
            for schema in (manifest.input_schema, manifest.output_schema):
                # Match jsonschema.validate (used by both host and worker) rather than
                # applying the newest metaschema to a contract written in another draft.
                jsonschema.validators.validator_for(schema).check_schema(schema)
            write_file(directory / "extension.py", source.encode())
            return await self.sandbox.execute(
                directory,
                manifest.model_dump(),
                "validate",
                {},
                verified_source=source.encode(),
                validation_workspace=validation_workspace,
            )
        except (SyntaxError, ValueError, jsonschema.SchemaError) as exc:
            raise BotError(f"Некоректний контракт розширення: {str(exc)[:500]}") from exc

    async def reference_values(self, request: str, manifest: dict, spec: dict) -> dict:
        semantics = math_semantics(request, manifest)
        oracle = {"semantics": semantics, "values": {}}
        if semantics == "sympy":
            expressions = math_expressions(spec, manifest.get("example", {}))
            oracle = await self.sandbox.execute(
                None, manifest, "reference", {"expressions": expressions}
            )
        oracle["image_contract"] = image_contract(request, spec)
        return oracle

    async def validate_candidate(
        self,
        request: str,
        contract: GenerationContract,
        generated: dict,
        *,
        directory: Path,
    ) -> dict:
        # Keep the persisted proposal consistent with the caller-owned values we actually test.
        if contract.overrides:
            generated["manifest"].update(contract.overrides)
        try:
            candidate = contract.validate_manifest(generated["manifest"])
        except (BotError, ValueError) as exc:
            raise ManifestValidationError(str(exc)) from exc
        with tempfile.TemporaryDirectory(prefix="team-validate-") as temporary:
            root = await asyncio.to_thread(Path(temporary).resolve)
            write_file(directory / "manifest.json", candidate.model_dump_json(indent=2).encode())
            workspace = root / "workspace"
            source = generated["source"]
            verify_explicit_execution_restrictions(request, source)
            result = await self.validate_source(
                candidate, source, directory, validation_workspace=workspace
            )
            manifest = candidate.model_dump()
            validated = {"manifest": manifest, "source": source}
            if candidate.kind == "tool":
                oracle = await self.reference_values(request, manifest, {})
                smoke_result = verify_smoke_result(request, manifest, result, oracle)
                checks = await check_addition_precision(self.sandbox, manifest, source, workspace)
                if checks:
                    smoke_result["addition_precision_checks"] = checks
                expression_checks = await check_expression_conformance(
                    self.sandbox, request, manifest, source, workspace
                )
                if expression_checks:
                    smoke_result["expression_checks"] = expression_checks
                smoke_result.update(
                    await self._image_smoke_checks(request, manifest, source, result, workspace)
                )
                validated["smoke_result"] = smoke_result
            return validated

    async def _image_smoke_checks(
        self,
        request: str,
        manifest: dict,
        source: str,
        result: dict,
        workspace: Path,
    ) -> dict:
        image_checks: dict = {}
        path = next(
            (result[key] for key in ("file_path", "image_path", "path") if key in result), None
        )
        valid_image_path = isinstance(path, str) and Path(path).suffix.casefold() in IMAGE_SUFFIXES
        if valid_image_path:
            metadata = await self.sandbox.execute(
                None, manifest, "inspect_image", {"path": path}, validation_workspace=workspace
            )
            if not metadata["nonblank"]:
                raise BotError("Зображення порожнє: потрібен намальований вміст, а не лише файл.")
            image_checks["image"] = metadata
        if not random_image_request(request):
            return image_checks
        if not valid_image_path:
            raise BotError("Генератор має повертати шлях до зображення у FILESYSTEM_ROOT.")
        with tempfile.TemporaryDirectory(prefix="team-images-") as temporary:
            directory = Path(temporary)
            write_file(directory / "extension.py", source.encode())
            checks = await self.sandbox.execute(directory, manifest, "image_probe", {})
        if not checks["passed"]:
            raise BotError(checks["feedback"])
        image_checks["image_checks"] = checks
        return image_checks

    async def execute_tests(self, generated: dict, tests: str, *, directory: Path) -> dict:
        """Execute the suite against a separate copy in the QA sandbox."""
        candidate = Manifest.model_validate(generated["manifest"])
        try:
            if len(tests.encode()) > MAX_TEST_BYTES:
                return {
                    "passed": False,
                    "target": "qa",
                    "feedback": f"QA-тести перевищують {MAX_TEST_BYTES} байтів.",
                }
            try:
                ast.parse(tests)
            except SyntaxError as exc:
                return {
                    "passed": False,
                    "target": "qa",
                    "feedback": f"Некоректний Python tests.py: {exc.msg}, рядок {exc.lineno}",
                }
            write_file(directory / "extension.py", generated["source"].encode())
            write_file(directory / "tests.py", tests.encode())
            return await self.sandbox.execute(directory, candidate.model_dump(), "test", {})
        except (BotError, ValueError, OSError) as exc:
            return {"passed": False, "target": "infrastructure", "feedback": str(exc)[-4000:]}
