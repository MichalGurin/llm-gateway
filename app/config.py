import math

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the AI Quality & Safety Gateway."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.example"),
        extra="ignore",
        case_sensitive=False,
    )

    APP_NAME: str = "ai-quality-gateway"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"
    GATEWAY_API_KEY: str = ""

    # Upstream LLM providers (populated via env in real deployments).
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_DEFAULT_MODEL: str = ""
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com"
    ANTHROPIC_VERSION: str = "2023-06-01"
    ANTHROPIC_DEFAULT_MODEL: str = ""
    DEFAULT_PROVIDER: str = "local"
    LOCAL_BASE_URL: str = "http://localhost:8001/v1"
    LOCAL_MODEL: str = "local-model"

    # Rate limiting / token budgeting.
    REDIS_URL: str = "redis://localhost:6379/0"
    RATE_LIMIT_ENABLED: bool = True
    TOKEN_BUCKET_CAPACITY: float = 8192.0
    TOKEN_REFILL_PER_SEC: float = 10.0
    DAILY_TOKEN_BUDGET: int = 100_000
    DEFAULT_MAX_COMPLETION_TOKENS: int = 1024
    MAX_COMPLETION_TOKENS: int = 4096

    # Safety / compliance.
    SAFETY_ENABLED: bool = True
    SAFETY_REDACT_PII: bool = True
    SAFETY_BLOCK_INJECTIONS: bool = True
    SAFETY_PLACEHOLDER: str = "[REDACTED]"

    # Self-healing: per-provider circuit breakers + jittered retries.
    CIRCUIT_BREAKER_ENABLED: bool = True
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = 5
    CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 30.0
    RETRY_ENABLED: bool = True
    RETRY_MAX_ATTEMPTS: int = 2
    RETRY_BASE_DELAY_SECONDS: float = 0.5
    RETRY_MAX_DELAY_SECONDS: float = 4.0

    # Self-healing: latency-aware routing (demote slow providers).
    LATENCY_AWARE_ROUTING_ENABLED: bool = True
    LATENCY_THRESHOLD_SECONDS: float = 10.0
    LATENCY_RECOVERY_FACTOR: float = 0.5
    LATENCY_EWMA_ALPHA: float = 0.2
    LATENCY_REPROBE_SECONDS: float = 120.0

    # Self-healing: automatic Redis reconnection backoff.
    REDIS_RECOVERY_BASE_SECONDS: float = 5.0
    REDIS_RECOVERY_MAX_SECONDS: float = 60.0

    # Self-healing: JSON/structured output validation retries.
    OUTPUT_VALIDATION_ENABLED: bool = True

    API_PREFIX: str = "/v1"
    REQUEST_TIMEOUT_SECONDS: float = 30.0
    GRPC_ENABLED: bool = False
    GRPC_PORT: int = 50051
    GRPC_BIND_HOST: str = "127.0.0.1"
    GRPC_TLS_CERT_FILE: str = ""
    GRPC_TLS_KEY_FILE: str = ""

    @field_validator("GATEWAY_API_KEY")
    @classmethod
    def validate_gateway_api_key(cls, value: str) -> str:
        if value and (len(value) < 32 or not value.isascii()):
            raise ValueError("GATEWAY_API_KEY must contain at least 32 ASCII characters")
        return value

    @field_validator("DEFAULT_PROVIDER")
    @classmethod
    def validate_default_provider(cls, value: str) -> str:
        if value not in {"local", "openai", "anthropic"}:
            raise ValueError("DEFAULT_PROVIDER must be local, openai, or anthropic")
        return value

    @model_validator(mode="after")
    def validate_token_limits(self) -> "Settings":
        if self.DEFAULT_MAX_COMPLETION_TOKENS < 1:
            raise ValueError("DEFAULT_MAX_COMPLETION_TOKENS must be greater than zero")
        if self.MAX_COMPLETION_TOKENS < self.DEFAULT_MAX_COMPLETION_TOKENS:
            raise ValueError("MAX_COMPLETION_TOKENS must be at least DEFAULT_MAX_COMPLETION_TOKENS")
        if self.DAILY_TOKEN_BUDGET < 1:
            raise ValueError("DAILY_TOKEN_BUDGET must be greater than zero")
        if self.TOKEN_BUCKET_CAPACITY < self.MAX_COMPLETION_TOKENS:
            raise ValueError("TOKEN_BUCKET_CAPACITY must be at least MAX_COMPLETION_TOKENS")
        if not math.isfinite(self.TOKEN_BUCKET_CAPACITY) or self.TOKEN_BUCKET_CAPACITY <= 0:
            raise ValueError("TOKEN_BUCKET_CAPACITY must be a finite positive number")
        if not math.isfinite(self.TOKEN_REFILL_PER_SEC) or self.TOKEN_REFILL_PER_SEC < 0:
            raise ValueError("TOKEN_REFILL_PER_SEC must be a finite non-negative number")
        if not math.isfinite(self.REQUEST_TIMEOUT_SECONDS) or self.REQUEST_TIMEOUT_SECONDS <= 0:
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be a finite positive number")
        if not 1 <= self.GRPC_PORT <= 65535:
            raise ValueError("GRPC_PORT must be between 1 and 65535")
        if self.SAFETY_REDACT_PII and not self.SAFETY_PLACEHOLDER:
            raise ValueError("SAFETY_PLACEHOLDER must not be empty when PII redaction is enabled")
        return self

    @model_validator(mode="after")
    def validate_self_healing_settings(self) -> "Settings":
        if self.CIRCUIT_BREAKER_FAILURE_THRESHOLD < 1:
            raise ValueError("CIRCUIT_BREAKER_FAILURE_THRESHOLD must be greater than zero")
        if not math.isfinite(self.CIRCUIT_BREAKER_COOLDOWN_SECONDS) or self.CIRCUIT_BREAKER_COOLDOWN_SECONDS <= 0:
            raise ValueError("CIRCUIT_BREAKER_COOLDOWN_SECONDS must be a finite positive number")
        if self.RETRY_MAX_ATTEMPTS < 1:
            raise ValueError("RETRY_MAX_ATTEMPTS must be greater than zero")
        if not math.isfinite(self.RETRY_BASE_DELAY_SECONDS) or self.RETRY_BASE_DELAY_SECONDS < 0:
            raise ValueError("RETRY_BASE_DELAY_SECONDS must be a finite non-negative number")
        if not math.isfinite(self.RETRY_MAX_DELAY_SECONDS) or self.RETRY_MAX_DELAY_SECONDS <= 0:
            raise ValueError("RETRY_MAX_DELAY_SECONDS must be a finite positive number")
        if self.RETRY_MAX_DELAY_SECONDS < self.RETRY_BASE_DELAY_SECONDS:
            raise ValueError("RETRY_MAX_DELAY_SECONDS must be at least RETRY_BASE_DELAY_SECONDS")
        if not math.isfinite(self.LATENCY_THRESHOLD_SECONDS) or self.LATENCY_THRESHOLD_SECONDS <= 0:
            raise ValueError("LATENCY_THRESHOLD_SECONDS must be a finite positive number")
        if not math.isfinite(self.LATENCY_RECOVERY_FACTOR) or not 0 < self.LATENCY_RECOVERY_FACTOR <= 1:
            raise ValueError("LATENCY_RECOVERY_FACTOR must be in (0, 1]")
        if not math.isfinite(self.LATENCY_EWMA_ALPHA) or not 0 < self.LATENCY_EWMA_ALPHA <= 1:
            raise ValueError("LATENCY_EWMA_ALPHA must be in (0, 1]")
        if not math.isfinite(self.LATENCY_REPROBE_SECONDS) or self.LATENCY_REPROBE_SECONDS <= 0:
            raise ValueError("LATENCY_REPROBE_SECONDS must be a finite positive number")
        if not math.isfinite(self.REDIS_RECOVERY_BASE_SECONDS) or self.REDIS_RECOVERY_BASE_SECONDS <= 0:
            raise ValueError("REDIS_RECOVERY_BASE_SECONDS must be a finite positive number")
        if not math.isfinite(self.REDIS_RECOVERY_MAX_SECONDS) or self.REDIS_RECOVERY_MAX_SECONDS < self.REDIS_RECOVERY_BASE_SECONDS:
            raise ValueError("REDIS_RECOVERY_MAX_SECONDS must be at least REDIS_RECOVERY_BASE_SECONDS")
        return self


settings = Settings()
