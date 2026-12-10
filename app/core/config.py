from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore" allows compose-only vars (e.g. DOMAIN, GRAFANA_*) in the same .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    PROJECT_NAME: str = "EchoShield"
    LOG_LEVEL: str = "INFO"

    # Worker pool & Whisper inference
    POOL_WORKERS: int | None = Field(default=None, ge=1, le=16)
    CPU_THREADS: int | None = Field(default=None, ge=1, le=16)
    MODEL_NAME: str = "base"
    DEVICE: str = "cpu"
    COMPUTE_TYPE: str = "int8"
    WHISPER_LANGUAGE: str | None = None
    BEAM_SIZE: int = Field(default=2, ge=1, le=10)
    VAD_FILTER: bool = False
    SAMPLING_RATE: int = 16000
    SILENCE_RMS_THRESHOLD: float = Field(default=0.005, ge=0.0)

    # Caches
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_TTL_SECONDS: int = Field(default=3600, validation_alias="CACHE_TTL_SECONDS")
    REDIS_CIRCUIT_COOLDOWN_SECONDS: float = Field(default=30.0, gt=0)
    LOCAL_CACHE_MAX_SIZE: int = Field(default=2048, ge=1)
    LOCAL_CACHE_TTL_SECONDS: int = Field(default=3600, ge=1)

    # WebSocket security & backpressure
    API_KEY: str | None = None
    MAX_CHUNK_BYTES: int = Field(default=2_097_152, ge=1)
    MAX_CONNECTIONS: int = Field(default=20, ge=1)
    RATE_LIMIT_CHUNKS_PER_MINUTE: int = Field(default=120, ge=1)
    MAX_INFLIGHT_POOL_TASKS: int | None = Field(default=None, ge=1)
    CHUNK_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)
    WS_IDLE_TIMEOUT_SECONDS: float = Field(default=300.0, gt=0)

    @field_validator(
        "POOL_WORKERS",
        "CPU_THREADS",
        "WHISPER_LANGUAGE",
        "API_KEY",
        "MAX_INFLIGHT_POOL_TASKS",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


settings = Settings()
