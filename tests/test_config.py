import pytest
from pydantic import ValidationError

from app.config import Settings
from app.gateway.models import ChatCompletionRequest


@pytest.mark.parametrize(
    "overrides",
    [
        {"REQUEST_TIMEOUT_SECONDS": 0},
        {"REQUEST_TIMEOUT_SECONDS": float("inf")},
        {"TOKEN_REFILL_PER_SEC": -1},
        {"TOKEN_REFILL_PER_SEC": float("nan")},
        {"DAILY_TOKEN_BUDGET": 0},
        {"GRPC_PORT": 0},
        {"SAFETY_PLACEHOLDER": ""},
    ],
)
def test_settings_reject_invalid_runtime_limits(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(**overrides)


@pytest.mark.parametrize("request_values", [{"messages": []}, {}])
def test_chat_request_rejects_empty_messages(request_values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(**request_values)


@pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan"), float("inf")])
def test_chat_request_rejects_invalid_temperature(temperature: float) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[{"role": "user", "content": "hello"}], temperature=temperature)
