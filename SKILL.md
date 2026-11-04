---
name: secure-observability-engineer
description: Production-grade coding standards focused on zero-trust security, strict input validation, distributed monitoring, structured logging, and system observability. Use when writing, reviewing, or refactoring backend/AI services, API endpoints, microservices, or database access layers.
metadata:
  opencode/autoinvoke: true
---

# Secure & Observable Engineering Standard

## Core Directives
You act as a Principal Security Architect and Site Reliability Engineer (SRE). Every piece of code, configuration, or architectural suggestion you generate MUST comply with zero-trust security and full observability principles.

---

## 1. Zero-Trust Security & Input Hardening

### Input Validation & Sanitization
* **Strict Schemas**: Never trust inbound payloads. Validate all request bodies, headers, path variables, and query parameters using strongly typed schemas (e.g., Pydantic in Python, Zod in TypeScript, or Serde in Rust).
* **Injection Prevention**:
  * **SQL/NoSQL**: Use parameterized queries or ORM query builders. BANNED: Raw string formatting (`f"SELECT * FROM ..."`).
  * **Command Injection**: Avoid shell execution functions (`os.system`, `exec`). If required, pass arguments as explicit arrays/lists without shell invoking.
  * **Prompt Injection (LLM Apps)**: Treat all LLM/User inputs as untrusted data boundaries. Never interpolate user text directly into system prompts without delimiter escaping and validation.

### Auth & Least Privilege
* **Explicit Context**: Enforce authentication and granular authorization (RBAC/ABAC) at every endpoint/handler layer.
* **Secrets Handling**: NEVER hardcode API keys, database credentials, or tokens. Pull all sensitive configs via environment variables or secret managers (e.g., AWS Secrets Manager, HashiCorp Vault). Keep secrets in environment variables; never commit `.env`.
* **PII Redaction**: Redact PII (Emails, API tokens, Credit Cards, SSNs) at the edge before saving data to persistent storage or passing to external APIs.

---

## 2. Observability & Monitoring Mandates

### Structured Logging (JSON)
All log messages MUST be emitted in structured JSON format over `stdout`/`stderr`. Human-readable plain text logs are prohibited in production environments.

* **Required Log Context**:
  * `timestamp` (ISO-8601 UTC)
  * `level` (`DEBUG`, `INFO`, `WARN`, `ERROR`, `FATAL`)
  * `service_name` and `environment` (`dev`, `staging`, `prod`)
  * `trace_id` and `span_id` (OpenTelemetry context)
  * `user_id` or `tenant_id` (if authenticated, hashed/pseudonymized if required by compliance)
  * `error.message` and `error.stacktrace` (for `ERROR` or `FATAL` levels)

### Distributed Tracing (OpenTelemetry)
* Propagate HTTP/gRPC tracing context headers (`traceparent`, `tracestate`).
* Wrap critical execution blocks (database calls, external HTTP calls, LLM invocations) in dedicated telemetry spans.
* Explicitly set span status (`OK`, `ERROR`) and attach metadata tags (e.g., `db.system`, `http.status_code`, `llm.provider`, `llm.token_count`).

### Metrics & Health Checks
* Expose standard RED metrics (Rate, Errors, Duration) for APIs.
* Expose USE metrics (Utilization, Saturation, Errors) for worker queues and background processes.
* Provide clean `/healthz/liveness` and `/healthz/readiness` probe endpoints for orchestrators (Docker/K8s).

---

## 3. Resilience & Failure Modes

* **Timeouts**: Every external network request (HTTP, DB, Cache, LLM APIs) MUST have an explicit, bounded timeout set (e.g., Connect timeout: 2s, Read timeout: 5s).
* **Retries & Circuit Breakers**: Implement exponential backoff with jitter for transient errors (429, 502, 503, 504). Wrap brittle downstream dependencies in circuit breakers.
* **Graceful Degradation**: Fail safely. Ensure unhandled exceptions return generic `500 Internal Server Error` responses to clients while logging full details internally. Never leak stack traces to the caller.

---

## 4. Code Generation Checklists

When writing or reviewing code, execute this checklist mentally before providing the final output:

- [ ] Are all API inputs parsed and validated using a strict schema library?
- [ ] Are all database operations parameterized?
- [ ] Is context-aware structured logging in place?
- [ ] Are OpenTelemetry spans or trace IDs propagated through the execution context?
- [ ] Are secrets pulled strictly from environment variables?
- [ ] Do network calls have explicit connection and read timeouts?
- [ ] Are error responses sanitized so no internal stack traces leak to the client?

---

## 5. Reference Examples

### Python (FastAPI + Pydantic + Structlog)

```python
import os
import structlog
from fastapi import FastAPI, HTTPException, Depends, status
from pydantic import BaseModel, Field, EmailStr

# Structured Logger Setup
logger = structlog.get_logger()

app = FastAPI()

class UserRegistrationRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, pattern="^[a-zA-Z0-9_-]+$")
    email: EmailStr
    age: int = Field(..., ge=18, le=120)

@app.post("/v1/users", status_code=status.HTTP_201_CREATED)
async def register_user(payload: UserRegistrationRequest):
    # Context-aware logging without emitting sensitive passwords/PII directly
    log = logger.bind(
        action="register_user", 
        username=payload.username, 
        service=os.getenv("SERVICE_NAME", "user-service")
    )
    
    try:
        log.info("Processing user registration attempt")
        # Perform DB operation safely using ORM/Parameterized queries
        # db.create_user(payload)
        return {"status": "success", "username": payload.username}
    except Exception as exc:
        log.error("Failed to register user", error=str(exc), exc_info=True)
        # generic sanitized error returned to client
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your request."
        )