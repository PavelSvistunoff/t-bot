"""Ground role decisions in exact, scoped source evidence."""

import json
import re
from difflib import SequenceMatcher

from t_bot.errors import BotError
from t_bot.research_sources import quote_mentions_identifiers

EVIDENCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "pointer": {"type": "string", "minLength": 1, "maxLength": 300},
        "quote": {"type": "string", "minLength": 1, "maxLength": 1000},
    },
    "required": ["pointer", "quote"],
}


class EvidenceError(BotError):
    def __init__(self, message: str, failure_kind: str):
        super().__init__(message)
        self.failure_kind = failure_kind


MAX_REVIEW_OBJECTIONS = 20
REVIEW_RESOLUTIONS_SCHEMA = {
    "type": "array",
    "maxItems": MAX_REVIEW_OBJECTIONS,
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "objection_id": {"type": "integer", "minimum": 0},
            "code": EVIDENCE_SCHEMA,
            "reason": {"type": "string", "minLength": 1, "maxLength": 1000},
        },
        "required": ["objection_id", "code", "reason"],
    },
}


def evidence_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def evidence_examples(context: dict) -> list[dict]:
    """Offer short, copyable leaf quotes; never normalize them into fabricated evidence."""
    examples: list[dict] = []

    def visit(value: object, pointer: str) -> None:
        if len(examples) >= 8:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, pointer + "/" + str(key).replace("~", "~0").replace("/", "~1"))
        elif isinstance(value, list):
            for index, item in enumerate(value[:2]):
                visit(item, pointer + f"/{index}")
        else:
            text = evidence_text(value)
            if text.strip():
                examples.append({"pointer": pointer, "quote": text[:160]})

    visit(context, "")
    return examples


def normalized_quote(text: str) -> str:
    return " ".join(text.split())


def nearest_excerpt(text: str, quote: str) -> str:
    """Return original text around the closest word-sequence match, not navigation by default."""
    words = list(re.finditer(r"\S+", text))
    if not words:
        return text[:600]
    match = SequenceMatcher(
        None, quote.split()[:200], [word.group() for word in words], autojunk=False
    ).find_longest_match()
    start = words[max(0, match.b - 8)].start()
    return text[start : start + 600]


def validate_evidence(item: dict, context: dict, *, page_quote: bool = False) -> None:
    pointer = item.get("pointer", "")
    try:
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise ValueError("Expected slash-prefixed JSON Pointer")
        value = context
        for part in pointer[1:].split("/"):
            if re.search(r"~(?![01])", part):
                raise ValueError("Invalid escape")
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", key):
                    raise ValueError("Invalid index")
                value = value[int(key)]
            else:
                value = value[key]
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise EvidenceError(
            f"Неіснуючий pointer {pointer!r}. Корінь — переданий evidence, без /evidence. "
            "Використай /implementation/source, а не implementation.source; "
            "масиви адресуй /spec/requirements/0. Скопіюй відповідний pointer і точну цитату "
            "з цих реальних прикладів: "
            + json.dumps(evidence_examples(context), ensure_ascii=False),
            "pointer",
        ) from exc
    text = evidence_text(value)
    quote = item.get("quote")
    matches = (
        isinstance(quote, str)
        and bool(quote.strip())
        and (normalized_quote(quote) in normalized_quote(text) if page_quote else quote in text)
    )
    if not matches:
        location = f" URL: {context.get('url', '')}." if page_quote else ""
        requirement = (
            "Пробільні символи нормалізуються; слова, числа й пунктуація мають збігатися. "
            if page_quote
            else "Збережи лапки, пробіли й переноси рядків коду. "
        )
        raise EvidenceError(
            f"Цитата за {pointer} не відповідає фактичному доказу.{location} "
            "Скопіюй дослівний уривок. "
            + requirement
            + "Не використовуй переказ або '...'. Найближчий реальний уривок: "
            + json.dumps(
                nearest_excerpt(text, quote if isinstance(quote, str) else ""), ensure_ascii=False
            ),
            "quote",
        )


def _resolve_source_check(check: dict, passages: list[dict]) -> dict:
    if "evidence_id" not in check:
        return check  # Historical reports and exact literal quotations.
    evidence_id = check["evidence_id"]
    selected = next((item for item in passages if item["evidence_id"] == evidence_id), None)
    if selected is None:
        raise EvidenceError(
            "Analyst: оберіть наявний evidence_id з source_passages, без вигадування.",
            "analyst_sources",
        )
    if any(key in check and check[key] != selected[key] for key in ("url", "quote")):
        raise EvidenceError(
            "Analyst: evidence_id суперечить URL або цитаті; поверніть лише evidence_id.",
            "analyst_sources",
        )
    return {**check, **selected}


def validate_analysis(
    analysis: dict,
    pages: list[dict],
    *,
    expected_objective: str | None = None,
    passages: list[dict] | None = None,
) -> None:
    """Each research conclusion must cite a read URL and an exact excerpt."""
    if expected_objective is not None and normalized_quote(
        analysis.get("objective", "")
    ) != normalized_quote(expected_objective):
        raise EvidenceError(
            "Analyst: початкова мета незмінна. Поверни objective дослівно: "
            + json.dumps(expected_objective, ensure_ascii=False)
            + ". Уточнюй реалізацію початкового запиту, не замінюй задачу "
            "обробкою вебсторінок або виправленням цитат.",
            "analyst_objective",
        )
    checks = analysis.get("source_checks")
    if not isinstance(checks, list) or not checks:
        raise EvidenceError(
            "Analyst: додай source_checks: [{conclusion, evidence_id}]. "
            "Кожен висновок спирається на готовий уривок source_passages, не snippet.",
            "analyst_sources",
        )
    resolved = []
    for check in checks:
        if not isinstance(check, dict) or not str(check.get("conclusion", "")).strip():
            raise EvidenceError("Analyst: потрібен змістовний conclusion.", "analyst_sources")
        check = _resolve_source_check(check, passages or [])
        page = next((page for page in pages if page["url"] == check.get("url")), None)
        if page is None:
            raise EvidenceError(
                "Analyst: url має належати успішно прочитаним web_pages: "
                + json.dumps([page["url"] for page in pages]),
                "analyst_sources",
            )
        validate_evidence({"pointer": "/text", "quote": check.get("quote")}, page, page_quote=True)
        if not quote_mentions_identifiers(check["conclusion"], check["quote"]):
            raise EvidenceError(
                "Analyst: цитата має стосуватися зазначеного API, а не загального опису. "
                "Обери evidence_id уривка, що містить відповідний ідентифікатор, "
                "або звузь conclusion до того, що справді підтверджено.",
                "analyst_sources",
            )
        resolved.append(check)
    analysis["source_checks"] = resolved


def _code_pointer(pointer: str) -> bool:
    return pointer == "/implementation/source" or pointer.startswith("/implementation/manifest/")


def _line_pointer(pointer: str) -> bool:
    return re.fullmatch(r"line [1-9][0-9]*", pointer) is not None


def _canonical_code_evidence(item: dict, context: dict) -> dict:
    """Repair an unambiguous line reference without changing its quoted text."""
    pointer = item.get("pointer", "")
    quote = item.get("quote", "")
    source = context.get("implementation", {}).get("source", "")
    if _line_pointer(pointer) and isinstance(quote, str) and quote.strip():
        if source.count(quote) == 1 and source.count("\n", 0, source.index(quote)) + 1 == int(
            pointer.split()[1]
        ):
            return {**item, "pointer": "/implementation/source"}
    return item


def _valid_code_evidence(item: dict, context: dict) -> bool:
    if not _code_pointer(item.get("pointer", "")):
        return False
    try:
        validate_evidence(item, context)
    except EvidenceError:
        return False
    return True


def anchored_review_objections(review: dict, context: dict) -> list[dict]:
    """Keep review allegations with real code anchors even if their basis is malformed."""
    if review.get("decision") not in {"developer", "pm"}:
        return []
    objections = []
    for item in review.get("justifications", []):
        code = item.get("code", {})
        canonical = _canonical_code_evidence(code, context)
        # Incorrect source line numbers are not accepted as justifications. A unique
        # exact source quote can still identify an allegation that needs disposition.
        if _line_pointer(canonical.get("pointer", "")):
            source = context.get("implementation", {}).get("source", "")
            quote = canonical.get("quote", "")
            if isinstance(quote, str) and quote.strip() and source.count(quote) == 1:
                canonical = {**canonical, "pointer": "/implementation/source"}
        if not _valid_code_evidence(canonical, context):
            continue
        impact = item.get("impact", "")
        if not isinstance(impact, str) or not impact.strip():
            continue
        objections.append({"code": canonical, "basis": item.get("basis", {}), "impact": impact})
    return objections


def validate_review_resolutions(review: dict, objections: list[dict], context: dict) -> None:
    """A later approval must explicitly dispose of earlier code-anchored objections."""
    if review.get("decision") != "approve" or not objections:
        return
    resolutions = review.get("resolutions", [])
    ids = [item.get("objection_id") for item in resolutions]
    if (
        len(ids) != len(objections)
        or any(type(index) is not int for index in ids)
        or set(ids) != set(range(len(objections)))
    ):
        raise EvidenceError(
            "Reviewer: approve не скасовує попередні зауваження. "
            "Для кожного objection_id додай resolutions із code={pointer,quote} "
            "і reason, що пояснює, чому дефект не підтверджується.",
            "review_unresolved",
        )
    for item in resolutions:
        if (
            not _valid_code_evidence(item.get("code", {}), context)
            or not str(item.get("reason", "")).strip()
        ):
            raise EvidenceError(
                "Reviewer: кожне спростування потребує фактичного коду та пояснення, не QA.",
                "review_unresolved",
            )


def validate_review_justifications(review: dict, context: dict) -> None:
    """Rejections need a code location, a requirement/rule and concrete impact per finding."""
    if review["decision"] == "approve":
        return
    findings = review.get("findings", [])
    justifications = review.get("justifications", [])
    if not findings or len(justifications) != len(findings):
        raise EvidenceError(
            "Reviewer: для кожного finding додай justifications із finding_index, "
            "code={pointer,quote}, basis={pointer,quote}, impact. "
            "code має посилатися лише на /implementation/source або /implementation/manifest; "
            "basis — /spec/..., /user_request або /quality_rules. "
            "Поясни конкретний наслідок, не лише стилістичну перевагу.",
            "review_basis",
        )
    indices = set()
    for item in justifications:
        index = item.get("finding_index")
        if type(index) is not int or index not in range(len(findings)) or index in indices:
            raise EvidenceError(
                "Reviewer: кожен finding_index має бути унікальним.", "review_basis"
            )
        indices.add(index)
        code = _canonical_code_evidence(item.get("code", {}), context)
        basis = item.get("basis", {})
        if not _code_pointer(code.get("pointer", "")) or not (
            basis.get("pointer") in {"/user_request", "/quality_rules"}
            or basis.get("pointer", "").startswith("/spec/")
        ):
            raise EvidenceError(
                "Reviewer: докази обмежені кодом Developer та вимогами; QA недоступний.",
                "review_scope",
            )
        validate_evidence(code, context)
        validate_evidence(basis, context)
        impact = item.get("impact", "")
        if not isinstance(impact, str) or not impact.strip():
            raise EvidenceError("Reviewer: поясни конкретний impact дефекту.", "review_basis")
