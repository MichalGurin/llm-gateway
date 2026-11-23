"""Prometheus metrics exported by the gateway."""

from prometheus_client import Counter, Histogram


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
