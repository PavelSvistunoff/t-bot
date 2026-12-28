"""Resolve explicit resource restrictions without changing legacy installed manifests."""

import re

RESOURCE_NAMES = {
    "workspace": (
        r"\b(?:file\s*system|filesystem|workspace|files?|файлов\w*\s+систем\w*|"
        r"файл\w*|робоч\w*\s+(?:каталог\w*|простір\w*))\b"
    ),
    "network": r"\b(?:network|internet|dns|мереж\w*|інтернет\w*)\b",
}
DENIED_ACCESS = re.compile(
    r"(?:must\s+not(?:\s+have)?|must\s+never|no|without|"
    r"не\s+(?:повинен|повинна|має|може)\s+(?:мати|отримувати)|"
    r"без|заборон[а-яіїєґ]+)\s+(?:(?:any|будь-якого)\s+)?(?:access\s+to|доступ\w*\s+до)\s+([^.!?;\n]{1,220})",
    re.IGNORECASE,
)


def denied_permissions(request: str) -> set[str]:
    """Recognize explicit access denials; broader natural-language intent is not a policy."""
    text = request.casefold()
    clauses = [
        re.split(r"\b(?:but|however|але|проте)\b", match[1], maxsplit=1)[0]
        for match in DENIED_ACCESS.finditer(text)
    ]
    denied = {
        permission
        for permission, names in RESOURCE_NAMES.items()
        if any(re.search(names, clause) for clause in clauses)
        or re.search(r"\b(?:no|without)\s+(?:" + names + r")\s+access\b", text)
    }
    return denied


def permission_allowed(manifest: dict, permission: str) -> bool:
    """Historical manifests explicitly retain their documented access behavior."""
    return manifest.get("permission_policy", "legacy") == "legacy" or permission in manifest.get(
        "permissions", []
    )
