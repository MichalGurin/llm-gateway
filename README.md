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

## Configuration

See `.env.example` (loaded via pydantic-settings). Key knobs:

- `SAFETY_ENABLED`, `SAFETY_REDACT_PII`, `SAFETY_BLOCK_INJECTIONS`, `SAFETY_PLACEHOLDER`
- `GATEWAY_API_KEY`, `RATE_LIMIT_ENABLED`, `TOKEN_BUCKET_CAPACITY`, `TOKEN_REFILL_PER_SEC`, `DAILY_TOKEN_BUDGET`
- `DEFAULT_MAX_COMPLETION_TOKENS`, `MAX_COMPLETION_TOKENS`
- `REDIS_URL`, `GRPC_ENABLED`, `GRPC_PORT`, `GRPC_BIND_HOST`, `DEFAULT_PROVIDER`
- `GRPC_TLS_CERT_FILE`, `GRPC_TLS_KEY_FILE` (required for non-loopback gRPC)
- `LOCAL_BASE_URL`, `LOCAL_MODEL`, `OPENAI_DEFAULT_MODEL`, `ANTHROPIC_DEFAULT_MODEL`
