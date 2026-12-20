"""Prometheus metrics exported by the gateway."""

from prometheus_client import Counter, Gauge, Histogram


REQUESTS_TOTAL = Counter(
    "llm_gateway_requests_total",
    "Total number of LLM gateway requests",
    ["provider", "outcome"],
)
REQUEST_DURATION = Histogram(
    "llm_gateway_request_duration_seconds",
    "LLM gateway request latency in seconds",
    ["provider"],
)
TOKENS_CONSUMED = Counter(
    "llm_gateway_tokens_consumed_total",
    "Total tokens consumed by the LLM gateway",
    ["provider"],
)
SAFETY_BLOCKS = Counter(
    "llm_gateway_safety_blocks_total",
    "Requests blocked by the safety layer",
    ["reason"],
)
SAFETY_REDACTIONS = Counter(
    "llm_gateway_safety_redactions_total",
    "PII redactions performed",
    ["pii_type"],
)
FALLBACKS = Counter(
    "llm_gateway_fallbacks_total",
    "Provider fallbacks triggered",
    ["from_provider", "to_provider"],
)
RATE_LIMITS = Counter(
    "llm_gateway_rate_limit_rejections_total",
    "Rate limit rejections",
)
EMBEDDINGS_REQUESTS_TOTAL = Counter(
    "llm_gateway_embeddings_requests_total",
    "Total number of embedding gateway requests",
    ["provider", "outcome"],
)
EMBEDDINGS_TOKENS_CONSUMED = Counter(
    "llm_gateway_embeddings_tokens_consumed_total",
    "Tokens consumed by embedding gateway requests",
    ["provider"],
)

# Self-healing: circuit breakers, jittered retries, latency-aware routing,
# output validation, and Redis backend health.
PROVIDER_CIRCUIT_STATE = Gauge(
    "llm_gateway_provider_circuit_state",
    "Per-provider circuit breaker state (0=closed, 1=open, 2=half-open)",
    ["provider"],
)
CIRCUIT_BREAKER_SKIPS = Counter(
    "llm_gateway_circuit_breaker_skips_total",
    "Provider requests bypassed because their circuit breaker was open",
    ["provider"],
)
PROVIDER_RETRIES = Counter(
    "llm_gateway_provider_retries_total",
    "Same-provider retries before falling over (outcome: recovered or exhausted)",
    ["provider", "outcome"],
)
PROVIDER_LATENCY_EWMA = Gauge(
    "llm_gateway_provider_latency_ewma_seconds",
    "Smoothed per-provider latency in seconds used by latency-aware routing",
    ["provider"],
)
PROVIDER_DEMOTIONS = Counter(
    "llm_gateway_provider_demotions_total",
    "Latency-aware routing demotions that shift traffic away from a provider",
    ["provider"],
)
OUTPUT_VALIDATION_RETRIES = Counter(
    "llm_gateway_output_validation_retries_total",
    "JSON/structured output validation retries (outcome: recovered, failed, or skipped_budget)",
    ["outcome"],
)
REDIS_BACKEND_UP = Gauge(
    "llm_gateway_redis_backend_up",
    "1 when Redis backs rate limiting and budgets, 0 when running on the in-memory fallback",
)
