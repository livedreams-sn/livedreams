"""Application configuration loaded from environment / .env."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_socket_path() -> Path:
    if platform.system() == "Linux":
        return Path("/run/livecam/model.sock")
    return Path("/tmp/livecam/model.sock")


def _default_shm_dir() -> Path:
    if platform.system() == "Linux":
        return Path("/dev/shm")
    return Path("/tmp/livecam/shm")


class Settings(BaseSettings):
    """Runtime settings for orchestrator, archiver, harness, and CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    profile: Literal["dev", "vps", "node"] = Field(default="dev", alias="LIVECAM_PROFILE")

    # Chain
    network: str = Field(default="local", alias="LIVECAM_NETWORK")
    netuid: int = Field(default=2, alias="LIVECAM_NETUID")
    chain_endpoint: str | None = Field(default=None, alias="BT_CHAIN_ENDPOINT")

    # Object storage (validator data + king release)
    storage_backend: Literal["local", "r2"] = Field(default="local", alias="LIVECAM_STORAGE_BACKEND")
    # All mutable state lives under one absolute directory (services may run as a dedicated user
    # with a read-only code dir). Relative paths given explicitly are kept as-is.
    state_dir: Path = Field(default=Path("~/.local/state/livecam"), alias="LIVECAM_STATE_DIR")
    local_store_dir: Path | None = Field(default=None, alias="LIVECAM_LOCAL_STORE_DIR")
    r2_account_id: str = Field(default="", alias="R2_ACCOUNT_ID")
    r2_access_key_id: SecretStr = Field(default=SecretStr(""), alias="R2_ACCESS_KEY_ID")
    r2_secret_access_key: SecretStr = Field(default=SecretStr(""), alias="R2_SECRET_ACCESS_KEY")
    # no default bucket: a validator that forgets one must not write to somebody else's
    r2_bucket_artifacts: str = Field(default="", alias="R2_BUCKET_ARTIFACTS")
    r2_bucket_public: str = Field(default="", alias="R2_BUCKET_PUBLIC")
    r2_bucket_archive: str = Field(default="", alias="R2_BUCKET_ARCHIVE")
    # Any S3-compatible store (AWS S3, MinIO, B2, Wasabi): overrides the R2 endpoint built from R2_ACCOUNT_ID.
    s3_endpoint_url: str | None = Field(default=None, alias="LIVECAM_S3_ENDPOINT_URL")
    s3_region: str = Field(default="auto", alias="LIVECAM_S3_REGION")

    # External API keys (never logged)
    taostats_api_key: SecretStr = Field(default=SecretStr(""), alias="TAOSTATS_API_KEY")
    venice_api_key: SecretStr = Field(default=SecretStr(""), alias="VENICE_API_KEY")
    openrouter_api_key: SecretStr = Field(default=SecretStr(""), alias="OPENROUTER_API_KEY")
    elevenlabs_api_key: SecretStr = Field(default=SecretStr(""), alias="ELEVENLABS_API_KEY")
    lium_api_key: SecretStr = Field(default=SecretStr(""), alias="LIUM_API_KEY")
    hf_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("HF_TOKEN", "HUGGING_FACE_API_KEY"),
    )

    # Crypto & artifact paths
    validator_key_path: Path | None = Field(default=None, alias="LIVECAM_VALIDATOR_KEY_PATH")
    socket_path: Path = Field(default_factory=_default_socket_path, alias="LIVECAM_SOCKET_PATH")
    shm_dir: Path = Field(default_factory=_default_shm_dir, alias="LIVECAM_SHM_DIR")

    # Observability & indexer
    obs_log_dir: Path | None = Field(default=None, alias="LIVECAM_OBS_LOG_DIR")
    obs_otlp_endpoint: str | None = Field(default=None, alias="LIVECAM_OTLP_ENDPOINT")
    indexer_db_path: Path | None = Field(default=None, alias="LIVECAM_INDEXER_DB_PATH")

    # CV metric model files (scripts/fetch-cv-assets.sh); never committed
    cv_assets_dir: Path = Field(
        default=Path("~/.cache/livecam/cv-assets"), alias="LIVECAM_CV_ASSETS_DIR"
    )

    @model_validator(mode="after")
    def _resolve_state_paths(self) -> Settings:
        self.state_dir = self.state_dir.expanduser()
        self.cv_assets_dir = self.cv_assets_dir.expanduser()
        if self.local_store_dir is None:
            self.local_store_dir = self.state_dir / "store"
        if self.obs_log_dir is None:
            self.obs_log_dir = self.state_dir / "logs"
        if self.indexer_db_path is None:
            self.indexer_db_path = self.state_dir / "indexer.sqlite3"
        self.local_store_dir = self.local_store_dir.expanduser()
        self.obs_log_dir = self.obs_log_dir.expanduser()
        self.indexer_db_path = self.indexer_db_path.expanduser()
        return self

    @property
    def store_dir(self) -> Path:
        assert self.local_store_dir is not None
        return self.local_store_dir

    @property
    def log_dir(self) -> Path:
        assert self.obs_log_dir is not None
        return self.obs_log_dir

    @property
    def indexer_db(self) -> Path:
        assert self.indexer_db_path is not None
        return self.indexer_db_path

    def secret_values(self) -> list[str]:
        """Return non-empty raw secret strings for log redaction."""
        candidates = [
            self.r2_access_key_id,
            self.r2_secret_access_key,
            self.taostats_api_key,
            self.venice_api_key,
            self.openrouter_api_key,
            self.elevenlabs_api_key,
            self.lium_api_key,
            self.hf_token,
        ]
        return [s.get_secret_value() for s in candidates if len(s.get_secret_value()) >= 6]


def load_settings() -> Settings:
    """Load settings from current environment and .env file."""
    return Settings()
