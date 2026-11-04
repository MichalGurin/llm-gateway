"""Shared exception types raised by the gateway pipeline."""


class GatewayError(Exception):
    """Base error for all gateway pipeline failures."""

    status_code: int = 500
    error_code: str = "gateway_error"

    def __init__(self, message: str = "gateway error") -> None:
        super().__init__(message)
        self.message = message


class SafetyBlockedError(GatewayError):
    """Raised when the safety layer decides a request is unsafe."""

    status_code: int = 400
    error_code: str = "safety_blocked"

    def __init__(
        self,
        message: str = "request blocked by safety layer",
        *,
        reason: str | None = None,
        risk_score: float = 0.0,
        redactions: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.risk_score = risk_score
        self.redactions = redactions or []


class RateLimitError(GatewayError):
    """Raised when a tenant exceeds its token bucket / budget quota."""

    status_code: int = 429
    error_code: str = "rate_limit_exceeded"


class InvalidRequestError(GatewayError):
    """Raised when a request exceeds a configured gateway limit."""

    status_code: int = 400
    error_code: str = "invalid_request"
