import json
import re
import sys
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, PrivateAttr, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from t_bot.errors import BotError

PositiveInt = Annotated[int, Field(gt=0)]


class HostService(BaseModel):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,119}$")]
    scope: Literal["user", "system"] = "user"
    log_file: Path | None = None
    restart: bool = False

    @field_validator("log_file")
    @classmethod
    def validate_log_file(cls, path: Path | None) -> Path | None:
        if path is not None and (not path.is_absolute() or ".." in path.parts):
            raise ValueError("Host service log_file must be an absolute path")
        return path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    telegram_bot_token: SecretStr = SecretStr("")
    telegram_connect_timeout_seconds: Annotated[int, Field(ge=1, le=60)] = 5
    telegram_read_timeout_seconds: Annotated[int, Field(ge=1, le=120)] = 5
    allowed_user_ids: Annotated[set[int], NoDecode] = Field(default_factory=set)
    host_services: Annotated[dict[str, HostService], Field(max_length=12)] = Field(
        default_factory=dict
    )
    ollama_base_url: str = "http://127.0.0.1:11434"
    default_model: str = "gemma4:12b"
    bot_timezone: str = "Europe/Kyiv"
    data_dir: Path = Path("data")
    extensions_dir: Path = Path("data/extensions")
    filesystem_root: Path = Path("workspace")
    attachment_max_bytes: Annotated[int, Field(ge=1, le=50_000_000)] = 50_000_000
    filesystem_max_file_bytes: PositiveInt = 262144
    sqlite_database_dir: Path | None = None
    internal_sqlite_user_ids: Annotated[set[int], NoDecode] = Field(default_factory=set)
    sqlite_query_timeout_seconds: PositiveInt = 5
    sqlite_max_rows: Annotated[int, Field(ge=1, le=1000)] = 100
    webpage_timeout_seconds: PositiveInt = 15
    webpage_max_bytes: Annotated[int, Field(ge=1024, le=5_242_880)] = 1_048_576
    webpage_max_chars: Annotated[int, Field(ge=256, le=48_000)] = 20_000
    web_search_timeout_seconds: PositiveInt = 15
    web_search_max_results: Annotated[int, Field(ge=1, le=10)] = 10
    console_timeout_seconds: PositiveInt = 30
    console_max_output_bytes: Annotated[int, Field(ge=256, le=65536)] = 6000
    screenshot_timeout_seconds: PositiveInt = 10
    screenshot_max_bytes: Annotated[int, Field(ge=1024, le=50_000_000)] = 20_000_000
    sandbox_memory_mb: PositiveInt = 512
    allowed_dependencies: Annotated[set[str], NoDecode] = Field(default_factory=set)
    max_parallel_tasks: PositiveInt = 2
    queue_size: PositiveInt = 32
    task_timeout_seconds: PositiveInt = 300
    model_timeout_seconds: PositiveInt = 120
    sandbox_timeout_seconds: PositiveInt = 30
    max_llm_calls: PositiveInt = 16
    extension_team_timeout_seconds: PositiveInt = 900
    extension_team_max_rounds: PositiveInt = 3
    extension_team_recovery_enabled: bool = False
    extension_team_stage_attempts: PositiveInt = 2
    extension_team_max_calls: PositiveInt = 24
    extension_team_stagnation_limit: PositiveInt = 3
    extension_team_no_progress_limit: PositiveInt = 6
    extension_team_fallback_models: list[str] = Field(default_factory=list)
    extension_developer_rules_file: Path | None = None
    max_delegation_depth: PositiveInt = 3
    max_context_chars: Annotated[int, Field(ge=4000)] = 48000
    max_input_chars: PositiveInt = 12000
    shutdown_timeout_seconds: PositiveInt = 20
    restart_cooldown_seconds: PositiveInt = 60

    _configured_storage_paths: tuple[Path, ...] = PrivateAttr(default=())

    @field_validator("host_services")
    @classmethod
    def validate_host_service_aliases(cls, value: dict[str, HostService]) -> dict[str, HostService]:
        if any(not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", alias) for alias in value):
            raise ValueError("HOST_SERVICES aliases must be lowercase identifiers")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or any(character.isspace() or ord(character) < 32 for character in value)
            or (parsed.port is not None and not 1 <= parsed.port <= 65535)
        ):
            raise ValueError("OLLAMA_BASE_URL must be an HTTP URL without credentials")
        return value.rstrip("/")

    @field_validator("bot_timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                "BOT_TIMEZONE must be a valid IANA timezone, e.g. Europe/Kyiv"
            ) from exc
        return value

    @field_validator(
        "allowed_user_ids", "internal_sqlite_user_ids", "allowed_dependencies", mode="before"
    )
    @classmethod
    def parse_access_lists(cls, value: object) -> object:
        if isinstance(value, str):
            return json.loads(value) if value.strip() else []
        return value

    @field_validator("allowed_user_ids", "internal_sqlite_user_ids")
    @classmethod
    def validate_users(cls, value: set[int]) -> set[int]:
        if any(user_id <= 0 for user_id in value):
            raise ValueError("User ID lists must contain positive Telegram user IDs")
        return value

    @field_validator("allowed_dependencies")
    @classmethod
    def validate_allowed_dependencies(cls, values: set[str]) -> set[str]:
        if len(values) > 64 or any(
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*==[a-zA-Z0-9_.+!-]+", value)
            for value in values
        ):
            raise ValueError("ALLOWED_DEPENDENCIES requires pinned package==version entries")
        return values

    @model_validator(mode="after")
    def validate_paths(self) -> "Settings":
        self._configured_storage_paths = tuple(
            path.absolute()
            for path in (
                self.data_dir,
                self.extensions_dir,
                self.filesystem_root,
                self.sqlite_database_dir or self.data_dir / "databases",
            )
        )
        self.data_dir = self.data_dir.resolve()
        self.extensions_dir = self.extensions_dir.resolve()
        self.filesystem_root = self.filesystem_root.resolve()
        self.sqlite_database_dir = (
            self.sqlite_database_dir or self.data_dir / "databases"
        ).resolve()
        self._resolve_developer_rules_file()
        for runtime in (Path(sys.prefix), Path(sys.base_prefix)):
            if any(
                path.is_relative_to(runtime.resolve())
                for path in (self.data_dir, self.extensions_dir)
            ):
                raise ValueError("State and extensions must be outside the Python runtime")
        if self.extensions_dir == self.data_dir:
            raise ValueError("EXTENSIONS_DIR must be separate from DATA_DIR")
        return self

    def _resolve_developer_rules_file(self) -> None:
        if self.extension_developer_rules_file is None:
            return
        source = self.extension_developer_rules_file.resolve()
        writable_roots = (self.filesystem_root, self.data_dir, self.extensions_dir)
        if any(source.is_relative_to(root) for root in writable_roots):
            raise ValueError(
                "EXTENSION_DEVELOPER_RULES_FILE must be outside bot-writable directories"
            )
        self.extension_developer_rules_file = source

    def require_telegram(self) -> None:
        if not self.telegram_bot_token.get_secret_value():
            raise BotError("Заповніть TELEGRAM_BOT_TOKEN у .env.")

    def prepare_directories(self) -> None:
        for path in (self.data_dir, self.extensions_dir):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)

    def allows(self, user_id: int) -> bool:
        # An empty list deliberately selects the public mode.
        return not self.allowed_user_ids or user_id in self.allowed_user_ids

    def is_private_operator(self, user_id: int, chat_id: int) -> bool:
        return user_id > 0 and chat_id == user_id and user_id in self.allowed_user_ids

    def authorize(self, user_id: int) -> None:
        if not self.allows(user_id):
            raise BotError("Доступ заборонено.")
