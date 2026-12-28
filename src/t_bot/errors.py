class BotError(Exception):
    """An expected failure with a message safe to show to the user."""


class QaRepairConflict(BotError):
    """QA attempted to change an executed scenario without contract-backed evidence."""


class ManifestValidationError(BotError):
    """The proposed manifest failed validation before source execution."""
