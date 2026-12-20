"""Tests for semantic/output validation: JSON parse checks, JSON Schema
enforcement, repair-prompt construction, response_format forwarding, and the
single repair round-trip in process_chat_completion."""

import json
from unittest import mock

import httpx
import pytest

from app.config import Settings
from app.gateway import metrics
from app.gateway.models import ChatCompletionRequest, ChatMessage
from app.gateway.providers import AnthropicProvider, LLMResponse, ProviderError, StreamChunk
from app.gateway.routing import FallbackChain
from app.gateway.service import GatewayService
from app.gateway.validation import (
    build_repair_messages,
    json_format_instruction,
    json_output_error,
    requires_valid_json,
    response_format_schema,
)
from tests.fakes import FakeProvider

MALFORMED = "{not json"
VALID = '{"ok": true}'

PERSON_SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {"name": {"type": "string"}},
}


class ScriptedComplete(FakeProvider):
    """FakeProvider that replays a scripted list of responses/exceptions."""

    def __init__(self, outcomes: list, *, name: str = "fake") -> None:
        super().__init__(name=name)
        self.outcomes = list(outcomes)
        self.received_response_formats: list = []

    async def complete(self, **kwargs) -> LLMResponse:
        self.calls += 1
        self.last_messages = kwargs["messages"]
        self.last_model = kwargs.get("model")
        self.last_response_format = kwargs.get("response_format")
        self.received_response_formats.append(self.last_response_format)
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_service(provider: FakeProvider, **overrides) -> GatewayService:
    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False, **overrides))
    service.fallback_chain = FallbackChain([provider])
    return service


def json_payload(**overrides) -> ChatCompletionRequest:
    fields = {
        "messages": [ChatMessage(role="user", content="hi")],
        "response_format": {"type": "json_object"},
    }
    fields.update(overrides)
    return ChatCompletionRequest(**fields)


def retries_outcome(outcome: str) -> float:
    return metrics.OUTPUT_VALIDATION_RETRIES.labels(outcome=outcome)._value.get()


# ---------------------------------------------------------------------------
# Unit: requires_valid_json
# ---------------------------------------------------------------------------


def test_requires_valid_json_detects_json_types() -> None:
    assert requires_valid_json({"type": "json_object"})
    assert requires_valid_json({"type": "json_schema", "schema": {"type": "object"}})
    assert not requires_valid_json({"type": "text"})
    assert not requires_valid_json({})
    assert not requires_valid_json(None)
    assert not requires_valid_json("json_object")  # non-dict is not a response_format


# ---------------------------------------------------------------------------
# Unit: json_output_error
# ---------------------------------------------------------------------------


def test_json_output_error_accepts_valid_json() -> None:
    assert json_output_error('{"a": 1}') is None
    assert json_output_error("[1, 2, 3]") is None
    assert json_output_error('"plain string"') is None


def test_json_output_error_reports_parse_failure() -> None:
    error = json_output_error("{'a': 1}")  # single quotes are not valid JSON
    assert error is not None
    assert "line 1" in error
    assert "column" in error
    assert json_output_error("not json at all") is not None


def test_json_output_error_flags_empty_or_non_text() -> None:
    assert json_output_error(None) == "model returned empty or non-text content"
    assert json_output_error("") == "model returned empty or non-text content"
    assert json_output_error("   ") == "model returned empty or non-text content"
    assert json_output_error(123) == "model returned empty or non-text content"


# ---------------------------------------------------------------------------
# Unit: JSON Schema validation
# ---------------------------------------------------------------------------


def test_response_format_schema_extracts_dict_schema_only() -> None:
    assert response_format_schema({"type": "json_schema", "schema": PERSON_SCHEMA}) == PERSON_SCHEMA
    assert response_format_schema({"type": "json_object"}) is None
    assert response_format_schema({"type": "json_schema", "schema": "not-a-dict"}) is None
    assert response_format_schema(None) is None
    assert response_format_schema("json_object") is None


def test_json_output_error_accepts_schema_valid_output() -> None:
    assert json_output_error('{"name": "ada"}', PERSON_SCHEMA) is None


def test_json_output_error_reports_schema_violation() -> None:
    """Valid JSON that violates the schema is still an error."""
    error = json_output_error('{"wrong": 1}', PERSON_SCHEMA)
    assert error is not None
    assert "required" in error
    assert "name" in error


def test_json_output_error_reports_violation_at_nested_path() -> None:
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
    }
    error = json_output_error('{"items": [1, "two"]}', schema)
    assert error is not None
    assert "$['items'][1]" in error
    assert "integer" in error


def test_json_output_error_syntax_error_takes_precedence() -> None:
    # Unparseable JSON is reported as a parse error even when a schema is supplied.
    assert "line 1" in json_output_error(MALFORMED, PERSON_SCHEMA)


def test_json_output_error_broken_schema_degrades_to_syntax_only() -> None:
    # A client-supplied schema jsonschema cannot run (unknown type keyword,
    # unresolvable $ref) must not block the response: valid JSON passes...
    assert json_output_error(VALID, {"type": "not-a-real-type"}) is None
    assert json_output_error(VALID, {"$ref": "#/definitions/missing"}) is None
    # ...and malformed JSON is still caught by the syntax check.
    assert json_output_error(MALFORMED, {"type": "not-a-real-type"}) is not None


# ---------------------------------------------------------------------------
# Unit: build_repair_messages
# ---------------------------------------------------------------------------


def test_build_repair_messages_appends_error_context() -> None:
    original = [ChatMessage(role="user", content="Give me JSON")]
    repair = build_repair_messages(original, MALFORMED, "Expecting property name")
    assert len(repair) == 3
    assert [m.role for m in repair] == ["user", "assistant", "user"]
    assert repair[0].content == "Give me JSON"
    assert repair[1].content == MALFORMED
    assert "Expecting property name" in repair[2].content
    assert "valid JSON" in repair[2].content
    # The original list must not be mutated.
    assert len(original) == 1


def test_build_repair_messages_embeds_schema() -> None:
    original = [ChatMessage(role="user", content="Give me JSON")]
    repair = build_repair_messages(
        original,
        '{"wrong": 1}',
        "'name' is a required property",
        {"type": "json_schema", "schema": PERSON_SCHEMA},
    )
    assert len(repair) == 3
    instruction = repair[2].content
    assert "JSON Schema" in instruction
    assert json.dumps(PERSON_SCHEMA) in instruction
    assert "'name' is a required property" in instruction


def test_build_repair_messages_json_object_names_the_target_explicitly() -> None:
    """A json_object repair instruction says 'JSON object', not just 'valid JSON'."""
    original = [ChatMessage(role="user", content="Give me JSON")]
    repair = build_repair_messages(
        original, MALFORMED, "Expecting property name", {"type": "json_object"}
    )
    assert "a single valid JSON object" in repair[2].content
    # The schema-less json_object prompt carries no schema text.
    assert "JSON Schema" not in repair[2].content


def test_build_repair_messages_json_schema_does_not_claim_object() -> None:
    """json_schema targets may be any JSON value; the schema text constrains them."""
    original = [ChatMessage(role="user", content="Give me JSON")]
    repair = build_repair_messages(
        original, MALFORMED, "Expecting value", {"type": "json_schema", "schema": {"type": "integer"}}
    )
    assert "JSON object" not in repair[2].content
    assert json.dumps({"type": "integer"}) in repair[2].content


def test_build_repair_messages_without_schema_has_no_schema_text() -> None:
    original = [ChatMessage(role="user", content="Give me JSON")]
    repair = build_repair_messages(original, MALFORMED, "Expecting property name")
    assert "JSON Schema" not in repair[2].content


# ---------------------------------------------------------------------------
# Unit: json_format_instruction (system-prompt translation for non-native APIs)
# ---------------------------------------------------------------------------


def test_json_format_instruction_variants() -> None:
    assert json_format_instruction({"type": "json_object"}) == (
        "Respond with a single valid JSON object and nothing else."
    )
    assert json_format_instruction({"type": "text"}) is None
    assert json_format_instruction(None) is None
    assert json_format_instruction("json_object") is None


def test_json_format_instruction_object_root_keeps_object_wording() -> None:
    """An explicit root type of "object" may keep object-specific wording."""
    instruction = json_format_instruction({"type": "json_schema", "schema": PERSON_SCHEMA})
    assert "a single valid JSON object" in instruction
    assert "JSON Schema" in instruction
    assert json.dumps(PERSON_SCHEMA) in instruction


def test_json_format_instruction_non_object_roots_do_not_claim_object() -> None:
    """Integer/array/string (and type-less or nullable) schemas must never be
    told to produce a 'JSON object'; they get the generic value wording plus
    the serialized schema."""
    for schema in (
        {"type": "integer"},
        {"type": "number"},
        {"type": "string"},
        {"type": "boolean"},
        {"type": "array", "items": {"type": "integer"}},
        {"type": ["object", "null"]},  # nullable: not a reliable object signal
        {"properties": {"name": {"type": "string"}}, "required": ["name"]},  # no root type
    ):
        instruction = json_format_instruction({"type": "json_schema", "schema": schema})
        assert "JSON object" not in instruction, schema
        assert "a single valid JSON value" in instruction, schema
        assert "JSON Schema" in instruction, schema
        assert json.dumps(schema) in instruction, schema


def test_json_format_instruction_unusable_schema_stays_generic() -> None:
    """Missing/non-dict schema: generic 'JSON value' wording — consistent with
    the gateway degrading to syntax-only validation for such requests."""
    for response_format in (
        {"type": "json_schema"},
        {"type": "json_schema", "schema": None},
        {"type": "json_schema", "schema": "not-a-dict"},
    ):
        assert json_format_instruction(response_format) == (
            "Respond with a single valid JSON value and nothing else."
        )


# ---------------------------------------------------------------------------
# Integration: repair round-trip in process_chat_completion
# ---------------------------------------------------------------------------


async def test_malformed_json_is_repaired_on_second_attempt() -> None:
    provider = ScriptedComplete(
        [
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
            LLMResponse(content=VALID, model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        before = retries_outcome("recovered")
        response = await service.process_chat_completion(json_payload())
        assert response.choices[0]["message"]["content"] == VALID
        assert provider.calls == 2
        # Repair prompt: original + flawed reply + correction request carrying the parse error.
        repair_messages = provider.last_messages
        assert len(repair_messages) == 3
        assert repair_messages[1].role == "assistant"
        assert repair_messages[1].content == MALFORMED
        assert "Parser error" in repair_messages[2].content
        assert retries_outcome("recovered") == before + 1
    finally:
        await service.close()


async def test_valid_json_is_returned_without_repair() -> None:
    provider = ScriptedComplete([LLMResponse(content=VALID, model="m", provider="fake")])
    service = make_service(provider)
    try:
        response = await service.process_chat_completion(json_payload())
        assert response.choices[0]["message"]["content"] == VALID
        assert provider.calls == 1
    finally:
        await service.close()


async def test_repair_that_is_still_malformed_returns_original() -> None:
    provider = ScriptedComplete(
        [
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        before = retries_outcome("failed")
        response = await service.process_chat_completion(json_payload())
        assert response.choices[0]["message"]["content"] == MALFORMED
        assert provider.calls == 2
        assert retries_outcome("failed") == before + 1
    finally:
        await service.close()


async def test_missing_response_format_skips_validation() -> None:
    provider = ScriptedComplete([LLMResponse(content=MALFORMED, model="m", provider="fake")])
    service = make_service(provider)
    try:
        payload = json_payload(response_format=None)
        response = await service.process_chat_completion(payload)
        assert response.choices[0]["message"]["content"] == MALFORMED
        assert provider.calls == 1  # no repair round-trip
    finally:
        await service.close()


async def test_validation_disabled_skips_repair() -> None:
    provider = ScriptedComplete([LLMResponse(content=MALFORMED, model="m", provider="fake")])
    service = make_service(provider, OUTPUT_VALIDATION_ENABLED=False)
    try:
        response = await service.process_chat_completion(json_payload())
        assert response.choices[0]["message"]["content"] == MALFORMED
        assert provider.calls == 1
    finally:
        await service.close()


async def test_provider_error_during_repair_returns_original() -> None:
    provider = ScriptedComplete(
        [
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
            ProviderError("fake", 503, "upstream down", retryable=True),
        ]
    )
    service = make_service(provider)
    try:
        before = retries_outcome("failed")
        response = await service.process_chat_completion(json_payload())
        assert response.choices[0]["message"]["content"] == MALFORMED
        assert provider.calls == 2
        assert retries_outcome("failed") == before + 1
    finally:
        await service.close()


async def test_budget_exhausted_skips_repair() -> None:
    provider = ScriptedComplete([LLMResponse(content=MALFORMED, model="m", provider="fake")])
    service = GatewayService(Settings(RATE_LIMIT_ENABLED=True))
    service.fallback_chain = FallbackChain([provider])

    consume_calls = {"n": 0}

    async def flaky_consume(key, tokens):
        consume_calls["n"] += 1
        return consume_calls["n"] == 1  # original request passes; repair gate is denied

    with mock.patch.object(service.daily_budget, "try_consume", flaky_consume):
        try:
            before = retries_outcome("skipped_budget")
            response = await service.process_chat_completion(json_payload())
            assert response.choices[0]["message"]["content"] == MALFORMED
            assert provider.calls == 1  # repair never ran
            assert retries_outcome("skipped_budget") == before + 1
        finally:
            await service.close()


async def test_json_schema_response_format_triggers_repair() -> None:
    provider = ScriptedComplete(
        [
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
            LLMResponse(content=VALID, model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        payload = json_payload(
            response_format={"type": "json_schema", "schema": {"type": "object"}}
        )
        response = await service.process_chat_completion(payload)
        assert response.choices[0]["message"]["content"] == VALID
        assert provider.calls == 2
    finally:
        await service.close()


async def test_streaming_is_not_repaired() -> None:
    """Validation is non-streaming only: streams pass through with a single upstream call."""

    class StreamingFake(FakeProvider):
        async def stream(self, **kwargs):
            self.calls += 1
            self.last_messages = kwargs["messages"]
            yield StreamChunk(type="content", text=MALFORMED)
            yield StreamChunk(type="done")

    provider = StreamingFake(name="fake")
    service = make_service(provider)
    try:
        chunks = []
        async for chunk in service.stream_chat_completion(json_payload()):
            chunks.append(chunk)
        assert provider.calls == 1
        assert "".join(c.text for c in chunks if c.type == "content") == MALFORMED
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Integration: JSON Schema enforcement and response_format forwarding
# ---------------------------------------------------------------------------


async def test_schema_violating_output_is_repaired() -> None:
    """Valid JSON that violates the schema triggers the repair round-trip, and
    the repair prompt carries both the violation and the schema."""
    provider = ScriptedComplete(
        [
            LLMResponse(content='{"wrong": 1}', model="m", provider="fake"),
            LLMResponse(content='{"name": "ada"}', model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        before = retries_outcome("recovered")
        payload = json_payload(
            response_format={"type": "json_schema", "schema": PERSON_SCHEMA}
        )
        response = await service.process_chat_completion(payload)
        assert response.choices[0]["message"]["content"] == '{"name": "ada"}'
        assert provider.calls == 2
        repair_messages = provider.last_messages
        assert repair_messages[1].content == '{"wrong": 1}'
        assert "required" in repair_messages[2].content
        assert "JSON Schema" in repair_messages[2].content
        assert json.dumps(PERSON_SCHEMA) in repair_messages[2].content
        assert retries_outcome("recovered") == before + 1
    finally:
        await service.close()


async def test_schema_valid_output_is_returned_without_repair() -> None:
    provider = ScriptedComplete(
        [LLMResponse(content='{"name": "ada"}', model="m", provider="fake")]
    )
    service = make_service(provider)
    try:
        payload = json_payload(
            response_format={"type": "json_schema", "schema": PERSON_SCHEMA}
        )
        response = await service.process_chat_completion(payload)
        assert response.choices[0]["message"]["content"] == '{"name": "ada"}'
        assert provider.calls == 1  # no repair round-trip
    finally:
        await service.close()


async def test_repair_attempt_forwards_response_format_upstream() -> None:
    """The repair round-trip re-applies the client's response_format so the
    upstream enforces JSON natively, not just via the repair prompt."""
    provider = ScriptedComplete(
        [
            LLMResponse(content=MALFORMED, model="m", provider="fake"),
            LLMResponse(content=VALID, model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        response_format = {"type": "json_object"}
        await service.process_chat_completion(json_payload(response_format=response_format))
        assert provider.calls == 2
        # Both the original and the repair call carry the constraint.
        assert provider.received_response_formats == [response_format, response_format]
    finally:
        await service.close()


async def test_schema_repair_attempt_forwards_response_format_upstream() -> None:
    provider = ScriptedComplete(
        [
            LLMResponse(content='{"wrong": 1}', model="m", provider="fake"),
            LLMResponse(content='{"name": "ada"}', model="m", provider="fake"),
        ]
    )
    service = make_service(provider)
    try:
        response_format = {"type": "json_schema", "schema": PERSON_SCHEMA}
        await service.process_chat_completion(json_payload(response_format=response_format))
        assert provider.calls == 2
        assert provider.received_response_formats == [response_format, response_format]
    finally:
        await service.close()


async def test_anthropic_repair_call_reapplies_system_instruction() -> None:
    """End-to-end through the real Anthropic adapter: the repair HTTP call must
    carry the provider-level system instruction (the Messages API has no native
    response_format) and must not include a response_format key."""
    requests_seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(json.loads(request.content))
        text = '{"wrong": 1}' if len(requests_seen) == 1 else '{"name": "ada"}'
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        client=client,
        api_key="test",
        base_url="https://test",
        anthropic_version="2023-06-01",
        default_model="test",
    )
    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False))
    service.fallback_chain = FallbackChain([provider])
    try:
        response_format = {"type": "json_schema", "schema": PERSON_SCHEMA}
        response = await service.process_chat_completion(
            json_payload(response_format=response_format)
        )
        assert response.choices[0]["message"]["content"] == '{"name": "ada"}'
        assert len(requests_seen) == 2
        # Both the original and the repair call convey the constraint via system.
        for payload in requests_seen:
            assert "response_format" not in payload
            assert "JSON Schema" in payload["system"]
            assert json.dumps(PERSON_SCHEMA) in payload["system"]
            # Explicit object root: the object-specific wording is retained.
            assert "a single valid JSON object" in payload["system"]
        # The repair call also carries the correction context in the conversation.
        assert requests_seen[1]["messages"][-1]["role"] == "user"
        assert "JSON Schema" in requests_seen[1]["messages"][-1]["content"]
    finally:
        await service.close()
        await client.aclose()


async def test_anthropic_repair_call_for_non_object_schema() -> None:
    """End-to-end with an array-root schema: both HTTP calls must carry
    instructions consistent with that schema (no 'JSON object' claim), and the
    repair conversation must not conflict with the system instruction."""
    names_schema = {"type": "array", "items": {"type": "string"}}
    requests_seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(json.loads(request.content))
        text = '{"wrong": 1}' if len(requests_seen) == 1 else '["ada", "grace"]'
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        client=client,
        api_key="test",
        base_url="https://test",
        anthropic_version="2023-06-01",
        default_model="test",
    )
    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False))
    service.fallback_chain = FallbackChain([provider])
    try:
        response_format = {"type": "json_schema", "schema": names_schema}
        response = await service.process_chat_completion(
            json_payload(response_format=response_format)
        )
        assert response.choices[0]["message"]["content"] == '["ada", "grace"]'
        assert len(requests_seen) == 2
        for payload in requests_seen:
            assert "response_format" not in payload
            assert "JSON Schema" in payload["system"]
            assert json.dumps(names_schema) in payload["system"]
            # Non-object root: no object claim, generic value wording instead.
            assert "JSON object" not in payload["system"]
            assert "a single valid JSON value" in payload["system"]
        # The repair call's correction context matches the schema and does not
        # upgrade to object wording that would conflict with the system prompt.
        repair_messages = requests_seen[1]["messages"]
        assert repair_messages[-1]["role"] == "user"
        repair_content = repair_messages[-1]["content"]
        assert "JSON Schema" in repair_content
        assert json.dumps(names_schema) in repair_content
        assert "JSON object" not in repair_content
    finally:
        await service.close()
        await client.aclose()


async def test_response_format_is_forwarded_to_provider() -> None:
    """The client's response_format reaches the provider adapter unchanged."""
    provider = FakeProvider(
        response=LLMResponse(content=VALID, model="m", provider="fake")
    )
    service = make_service(provider)
    try:
        response_format = {"type": "json_object"}
        await service.process_chat_completion(json_payload(response_format=response_format))
        assert provider.calls == 1
        assert provider.last_response_format == response_format
    finally:
        await service.close()


async def test_streaming_forwards_response_format_to_provider() -> None:
    class StreamingFake(FakeProvider):
        async def stream(self, **kwargs):
            self.calls += 1
            self.last_messages = kwargs["messages"]
            self.last_response_format = kwargs.get("response_format")
            yield StreamChunk(type="content", text=VALID)
            yield StreamChunk(type="done")

    provider = StreamingFake(name="fake")
    service = make_service(provider)
    try:
        response_format = {"type": "json_object"}
        async for _ in service.stream_chat_completion(
            json_payload(response_format=response_format)
        ):
            pass
        assert provider.calls == 1
        assert provider.last_response_format == response_format
    finally:
        await service.close()