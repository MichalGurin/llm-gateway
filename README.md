# AI Quality & Safety Gateway

Lightweight FastAPI reverse proxy / LLMOps middleware that sits between client apps and
LLM providers (OpenAI, Anthropic, local open-source models via vLLM).

- FastAPI app shell with pure-ASGI middleware (request-id, logging)
- Safety layer: PII redaction + prompt-injection detection
- Token bucket (Redis-backed w/ in-memory fallback) + token estimation
- Token budget guard for embedding calls, same as chat completions
- Provider adapters (OpenAI / Anthropic / vLLM) + smart fallback chain
- SSE streaming response proxy (content/usage/done frames → OpenAI SSE format)
- OpenAI-compatible embeddings proxy (`POST /v1/embeddings`) for vector stores / RAG pipelines
- gRPC + protobuf internal contract (`llm_gateway.GatewayService.ChatCompletion`) with `grpc.aio` server
- Prometheus metrics for provider requests, latency, token usage, safety, fallbacks and rate limits
- Self-healing: per-provider circuit breakers, jittered retries, latency-aware routing,
  automatic Redis reconnection, JSON output validation/repair, Docker healthchecks and
  worker recycling

## Quickstart

```bash
uv venv
uv pip install -r requirements.txt
python -c "import secrets; print(secrets.token_hex(32))"
# Set the generated value as GATEWAY_API_KEY in your environment before starting.
uv run uvicorn app.main:app --reload --port 8000
```

The generated gRPC code requires `grpcio>=1.85.0` and `protobuf>=7.35.1`; both are
included in `requirements.txt`. To regenerate the checked-in gRPC modules or run
the test suite, install the development dependencies with
`uv pip install -r requirements-dev.txt`.

Run tests with `uv run pytest`.

The chat endpoint and gRPC require the same configured bearer API key. Requests
are rejected with `503` until `GATEWAY_API_KEY` is set to a random ASCII value
of at least 32 characters. Send it as `Authorization: Bearer <key>`. Do not
commit the key. Docker Compose also requires `GATEWAY_API_KEY` in the shell or
its `.env` file.

Redis is used for shared rate limits and daily budgets when available; the gateway
falls back to in-memory limits if Redis is unavailable. `docker compose up` starts
the gateway and Redis. The local PostgreSQL service is for the configured
PostgreSQL MCP server and uses development-only credentials.
Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in your environment to use a hosted
provider; configure `LOCAL_BASE_URL` and `LOCAL_MODEL` for an OpenAI-compatible
self-hosted server. Local is the default provider. Set `DEFAULT_PROVIDER`,
`OPENAI_DEFAULT_MODEL`, or `ANTHROPIC_DEFAULT_MODEL` to route requests to another
configured provider; these settings also determine provider-specific fallback
model IDs. Requests may provide a configured `model` to override the default.
`DEFAULT_MAX_COMPLETION_TOKENS` reserves the default output budget per request;
`MAX_COMPLETION_TOKENS` is the hard per-request output cap. Prompt and reserved
completion tokens are charged against both the token bucket and daily budget.
Caller-supplied `user` and `tenant` fields do not affect quota identity.

gRPC is disabled by default. It binds to loopback by default; a non-loopback bind
requires TLS certificate and key files. In Docker Compose, place the files under
`./certs`, set `GRPC_ENABLED=true`, `GRPC_BIND_HOST=0.0.0.0`, and configure
`GRPC_TLS_CERT_FILE=/certs/server.crt` and `GRPC_TLS_KEY_FILE=/certs/server.key`.
The cert directory is mounted read-only into the gateway container.

## Endpoints

- `GET /health` - liveness probe
- `GET /healthz/liveness` - Kubernetes liveness probe
- `GET /healthz/readiness` - Kubernetes readiness probe (503 when no configured LLM provider is reachable)
- `GET /metrics` - Prometheus scrape endpoint
- `POST /v1/chat/completions` - chat completion proxy (safety + budget gate; SSE when `stream: true`)
- `POST /v1/embeddings` - OpenAI-compatible embeddings proxy (token budget gate; vectors normalized to OpenAI format)
- `ChatCompletion` (unary) - internal gRPC contract (`llm_gateway.GatewayService`, port 50051 via `GRPC_ENABLED`)

## Embeddings

`POST /v1/embeddings` accepts the OpenAI embeddings request shape (`model` and `input`
as a string or a list of strings) and proxies it to the configured OpenAI-compatible
embeddings backend (OpenAI when `OPENAI_API_KEY` is set, otherwise the local
OpenAI-compatible server configured via `LOCAL_BASE_URL` / `LOCAL_MODEL`). The response
uses the OpenAI embeddings format (`object: "list"`, per-item `index` + `embedding`,
and `usage.prompt_tokens` / `usage.total_tokens`).

Embedding calls pass through the same token bucket and daily token budget gates as
chat completions (under the `llm:gw:embeddings:<principal>` rate-limit key) and are
counted in the `llm_gateway_embeddings_requests_total` and
`llm_gateway_embeddings_tokens_consumed_total` Prometheus metrics. Upstream failures
raise `ProviderError` and are observable through the existing provider metrics.

This lets retrieval-augmented applications (for example the RAG chain) send both their
chat completions and embedding requests through a single gateway endpoint instead of
calling the model servers directly.

Chat requests must contain at least one message. If supplied, `temperature` must be
finite and between 0 and 2; invalid request values are rejected before contacting a provider.

## Self-Healing

The gateway recovers from upstream failures without operator intervention.

### Circuit breakers per provider

Each provider adapter (OpenAI / Anthropic / local vLLM) is wrapped in a circuit breaker.
After `CIRCUIT_BREAKER_FAILURE_THRESHOLD` consecutive transient failures (5xx, timeouts,
connection errors, 429s) the circuit opens for `CIRCUIT_BREAKER_COOLDOWN_SECONDS`; requests
then bypass that provider immediately instead of waiting for upstream timeouts, and the
fallback chain routes around it. After the cooldown a single half-open probe request is
allowed through: success closes the circuit, failure re-opens it. Breaker state is exposed
as `llm_gateway_provider_circuit_state` (0=closed, 1=open, 2=half-open) and bypasses are
counted in `llm_gateway_circuit_breaker_skips_total`. Health probes bypass the breaker, so
`/healthz/readiness` always reflects real provider reachability.

### Exponential backoff with jitter

Transient errors (408, 429, 500, 502, 503, 504 and transport errors) are retried in place
up to `RETRY_MAX_ATTEMPTS` times using tenacity with randomized exponential backoff
(`RETRY_BASE_DELAY_SECONDS` … `RETRY_MAX_DELAY_SECONDS`). Full jitter spreads retry storms
so recovering providers are not hit by a thundering herd. Retries happen per provider
before the fallback chain moves on; retry outcomes are counted in
`llm_gateway_provider_retries_total{outcome="recovered|exhausted"}`. Streams are only
retried before the first content chunk is emitted — once content has been committed to
the client, a mid-stream failure is terminal and propagates.

### Latency-aware routing

The fallback chain tracks an exponentially-weighted moving average of per-provider
latency (time-to-first-token for streams). When a provider's EWMA exceeds
`LATENCY_THRESHOLD_SECONDS` (e.g. a vLLM TTFT or queue-depth spike), it is demoted to the
end of the chain and traffic shifts to the remaining providers; it is promoted back once
its latency drops below `LATENCY_RECOVERY_FACTOR × threshold` (hysteresis) or after
`LATENCY_REPROBE_SECONDS` to allow a test request. Current EWMA values are exported as
`llm_gateway_provider_latency_ewma_seconds` and demotions as
`llm_gateway_provider_demotions_total`.

### Automatic Redis reconnection

The token bucket and daily budget keep working when Redis is down (in-memory fallback),
but they do not stay stuck there: a shared availability tracker probes Redis again with
exponential backoff (`REDIS_RECOVERY_BASE_SECONDS` … `REDIS_RECOVERY_MAX_SECONDS`) and
resumes Redis-backed rate limiting and budget tracking automatically once Redis
recovers. Backend state is exported as `llm_gateway_redis_backend_up`.

### Output validation retries

When a client requests structured output (`response_format: {"type": "json_object"}` or
`"json_schema"`) and the model returns unparseable JSON — or JSON that violates the
supplied schema — the gateway appends the parser/schema error (and the schema itself) to
the prompt, showing the flawed reply as the assistant turn, and re-runs the request once.
The repaired response is returned only if it passes; otherwise the original is returned
unchanged. The repair round-trip is gated by the same token bucket and daily budget, so it
can never spend tokens the tenant does not have. Outcomes are counted in
`llm_gateway_output_validation_retries_total{outcome="recovered|failed|skipped_budget"}`.
`response_format` is forwarded upstream on both the original and the repair attempt:
OpenAI-compatible providers (OpenAI, vLLM) receive it natively (guided decoding), and
Anthropic receives it as a system-prompt instruction (its API has no native equivalent).
Streaming responses are not validated (validation is non-streaming only).

### Infrastructure-level healing

- **Docker HEALTHCHECK** probes `/healthz/liveness` every 30s, so a hung Uvicorn event
  loop is restarted by the container runtime.
- **`restart: unless-stopped`** on every docker-compose service recovers from crashes
  and OOM kills; Redis has its own healthcheck and the gateway waits for it
  (`condition: service_healthy`).
- **Worker recycling**: the container runs gunicorn with Uvicorn workers and
  `--max-requests 10000 --max-requests-jitter 1000`, recycling workers before slow
  memory leaks accumulate. `--timeout 0` keeps long LLM streams alive. Set
  `WEB_CONCURRENCY` to scale workers (must stay `1` when `GRPC_ENABLED=true`).
- **Readiness gating**: `/healthz/readiness` returns 503 when every configured upstream
  is down, pulling the gateway out of load-balancer rotation until a provider recovers.

## Configuration

See `.env.example` (loaded via pydantic-settings). Key knobs:

- `SAFETY_ENABLED`, `SAFETY_REDACT_PII`, `SAFETY_BLOCK_INJECTIONS`, `SAFETY_PLACEHOLDER`
- `GATEWAY_API_KEY`, `RATE_LIMIT_ENABLED`, `TOKEN_BUCKET_CAPACITY`, `TOKEN_REFILL_PER_SEC`, `DAILY_TOKEN_BUDGET`
- `DEFAULT_MAX_COMPLETION_TOKENS`, `MAX_COMPLETION_TOKENS`
- `REDIS_URL`, `GRPC_ENABLED`, `GRPC_PORT`, `GRPC_BIND_HOST`, `DEFAULT_PROVIDER`
- `GRPC_TLS_CERT_FILE`, `GRPC_TLS_KEY_FILE` (required for non-loopback gRPC)
- `LOCAL_BASE_URL`, `LOCAL_MODEL`, `OPENAI_DEFAULT_MODEL`, `ANTHROPIC_DEFAULT_MODEL`
- `CIRCUIT_BREAKER_ENABLED`, `CIRCUIT_BREAKER_FAILURE_THRESHOLD`, `CIRCUIT_BREAKER_COOLDOWN_SECONDS`
- `RETRY_ENABLED`, `RETRY_MAX_ATTEMPTS`, `RETRY_BASE_DELAY_SECONDS`, `RETRY_MAX_DELAY_SECONDS`
- `LATENCY_AWARE_ROUTING_ENABLED`, `LATENCY_THRESHOLD_SECONDS`, `LATENCY_RECOVERY_FACTOR`, `LATENCY_EWMA_ALPHA`, `LATENCY_REPROBE_SECONDS`
- `REDIS_RECOVERY_BASE_SECONDS`, `REDIS_RECOVERY_MAX_SECONDS`
- `OUTPUT_VALIDATION_ENABLED`
- `WEB_CONCURRENCY` (gunicorn worker count in Docker; keep `1` when gRPC is enabled)
