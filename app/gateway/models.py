"""Request/response models for the chat completions gateway."""

from typing import Any, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChatMessage(BaseModel):
    """A single chat message (OpenAI-style role/content shape)."""

    model_config = ConfigDict(extra="allow")

    role: str = "user"
    content: Optional[str] = None
    name: Optional[str] = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    provider: str = ""
    choices: list[dict[str, Any]] = Field(default_factory=list)
    usage: Optional[Usage] = None


class EmbeddingRequest(BaseModel):
    """Inbound embedding request accepted by the gateway (OpenAI-compatible)."""

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    input: Union[str, List[str]] = Field(...)

    @model_validator(mode="after")
    def validate_input(self) -> "EmbeddingRequest":
        values = self.model_dump()
        texts = values.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("input must be a non-empty string or a list of non-empty strings")
        return self


class EmbeddingsResponse(BaseModel):
    """OpenAI-compatible embeddings API response."""

    model_config = ConfigDict(extra="allow")

    object: str = "list"
    model: str = ""
    data: List[dict[str, Any]] = Field(default_factory=list)
    usage: Optional[Usage] = None


class ChatCompletionChunk(BaseModel):
    id: str = ""
    object: str = "chat.completion.chunk"
    created: int = 0
    model: str = ""
    choices: list[dict[str, Any]] = Field(default_factory=list)
    usage: Optional[Usage] = None


class ChatCompletionRequest(BaseModel):
    """Inbound chat completion request accepted by the gateway."""

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[ChatMessage] = Field(default_factory=list, min_length=1)
    stream: bool = False
    temperature: Optional[float] = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    user: Optional[str] = None
    tenant: Optional[str] = None
    # OpenAI-style output constraint (e.g. {"type": "json_object"}). Captured so
    # the gateway can validate/repair structured output; forwarded upstream via
    # the request body's extra fields by callers that need it.
    response_format: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def require_messages(self) -> "ChatCompletionRequest":
        if not self.messages:
            raise ValueError("at least one message is required")
        return self
