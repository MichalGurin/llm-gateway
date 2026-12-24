"""Output (semantic) validation and repair-prompt helpers.

When a client requests structured (JSON) output, the gateway validates the
model's reply before returning it. With ``response_format: {"type":
"json_schema", "schema": {...}}`` the parsed document is additionally
validated against the JSON Schema, so both syntax slips and schema violations
are caught. Malformed output is repaired by appending the parsing/validation
error (and the schema, when supplied) to the prompt and re-running the request
once, so transient model formatting slips heal automatically instead of
surfacing as broken payloads to the client.
"""

import hashlib
import json
import logging
from typing import Any, Optional

import jsonschema

from app.gateway.models import ChatMessage

logger = logging.getLogger(__name__)

# Cache of prepared schemas (validator instance + serialized schema string),
# keyed by a stable hash of the schema. Populated lazily on first use per
# schema so import time stays free of schema work.
_schema_cache: dict[str, dict] = {}


def _cached_schema(schema: dict) -> dict:
    """Return ``{"validator": ..., "serialized": json.dumps(schema), ...}`` for ``schema``.

    The entry is created on first sight of the schema and reused afterwards,
    avoiding repeated ``validator_for`` calls and schema re-serialization.
    """
    key = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
    entry = _schema_cache.get(key)
    if entry is None:
        entry = {
            "validator": jsonschema.validators.validator_for(schema)(schema),
            "serialized": json.dumps(schema),
        }
        _schema_cache[key] = entry
    return entry


def requires_valid_json(response_format: Optional[Any]) -> bool:
    """Whether the request's ``response_format`` demands parseable JSON output."""
    if not isinstance(response_format, dict):
        return False
    return response_format.get("type") in {"json_object", "json_schema"}


def response_format_schema(response_format: Optional[Any]) -> Optional[dict]:
    """Extract the JSON Schema from a ``response_format``, if one was supplied."""
    if not isinstance(response_format, dict):
        return None
    schema = response_format.get("schema")
    return schema if isinstance(schema, dict) else None


def _schema_violation(data: Any, schema: dict) -> Optional[str]:
    """Validate parsed JSON ``data`` against ``schema``; return the first error."""
    try:
        validator = _cached_schema(schema)["validator"]
        validator.validate(data)
    except jsonschema.ValidationError as exc:
        path = "$" + "".join(
            f"[{part!r}]" if isinstance(part, str) else f"[{part}]" for part in exc.absolute_path
        )
        return f"JSON does not match schema at {path}: {exc.message}"
    except Exception as exc:  # noqa: BLE001
        # Malformed client-supplied schemas raise version-specific errors we do
        # not enumerate (SchemaError, UnknownType, unresolvable $ref, ...). A
        # broken schema must not block the response; degrade to syntax-only
        # validation and warn.
        logger.warning(
            "invalid JSON schema in response_format; skipping schema validation: %s", exc
        )
        return None


def json_output_error(content: Optional[str], schema: Optional[dict] = None) -> Optional[str]:
    """Return a human-readable validation error for ``content``, or ``None`` if valid.

    Checks JSON syntax first; when a ``schema`` is supplied, a document that
    parses but violates the schema is also reported as an error.
    """
    if not isinstance(content, str) or not content.strip():
        return "model returned empty or non-text content"
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        return f"{exc.msg} at line {exc.lineno} column {exc.colno}"
    if schema is not None:
        return _schema_violation(data, schema)
    return None


def build_repair_messages(
    original: list[ChatMessage],
    malformed_content: str,
    parse_error: str,
    response_format: Optional[dict] = None,
) -> list[ChatMessage]:
    """Build the repair prompt: original conversation + flawed reply + correction request.

    ``response_format`` is the client's original output constraint. When it
    carries a JSON Schema, the schema is embedded in the correction so the
    model can fix schema violations, not just syntax errors; ``json_object``
    requests get an explicit "JSON object" target in the instruction.
    """
    schema = response_format_schema(response_format)
    format_type = response_format.get("type") if isinstance(response_format, dict) else None
    target = "a single valid JSON object" if format_type == "json_object" else "valid JSON"
    instruction = (
        "Your previous response was not valid. Parser error: "
        f"{parse_error}. Respond again with only {target} and no explanations "
        "or markdown fences."
    )
    if schema is not None:
        instruction += f" The JSON must match this JSON Schema: {_cached_schema(schema)['serialized']}"
    return [
        *original,
        ChatMessage(role="assistant", content=malformed_content),
        ChatMessage(role="user", content=instruction),
    ]


def _schema_root_is_object(schema: dict) -> bool:
    """Whether the schema's explicit root ``type`` is exactly ``"object"``.

    Conservative by design: a missing ``type``, nullable unions such as
    ``["object", "null"]``, or composition via ``allOf``/``$ref`` do not
    reliably imply an object, so callers keep the generic "JSON value"
    wording instead of guessing.
    """
    return schema.get("type") == "object"


def json_format_instruction(response_format: Optional[Any]) -> Optional[str]:
    """Translate an OpenAI-style ``response_format`` into a system-prompt instruction.

    Used by providers whose API has no native ``response_format`` parameter
    (Anthropic), so the JSON/Schema constraint still reaches the model.
    ``json_schema`` requests are never told to produce a JSON *object* unless
    the schema's explicit root type is ``object``; a missing or non-dict
    schema degrades to the generic "JSON value" wording, consistent with the
    gateway's syntax-only validation for such requests.
    Returns ``None`` when no JSON constraint was requested.
    """
    if not isinstance(response_format, dict):
        return None
    format_type = response_format.get("type")
    if format_type == "json_object":
        return "Respond with a single valid JSON object and nothing else."
    if format_type == "json_schema":
        schema = response_format.get("schema")
        if isinstance(schema, dict):
            target = (
                "a single valid JSON object"
                if _schema_root_is_object(schema)
                else "a single valid JSON value"
            )
            return (
                f"Respond with {target} matching this JSON Schema, "
                f"with no markdown fences or explanations: "
                f"{_cached_schema(schema)['serialized']}"
            )
        return "Respond with a single valid JSON value and nothing else."
    return None
