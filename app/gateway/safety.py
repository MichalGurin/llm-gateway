"""Safety layer: PII redaction and prompt-injection detection."""

import re
from dataclasses import dataclass, field
from typing import Optional

from app.gateway.models import ChatMessage


REDACTED_PLACEHOLDER = "[REDACTED]"

# (compiled regex, pii type) - applied in order.
PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "API_KEY"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS_ACCESS_KEY"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "EMAIL"),
    (re.compile(r"\+?\d[\d\s().-]{7,14}\d"), "PHONE"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "SSN"),
    (re.compile(r"(?<![\d])(?:\d[ -]?){13,16}(?!\d)"), "CREDIT_CARD"),
]

# (compiled regex, hit label, severity 0..1) - applied in order.
INJECTION_PATTERNS: list[tuple[re.Pattern[str], str, float]] = [
    (
        re.compile(
            r"(?i)\bignore\s+(?:all\s+|any\s+|the\s+|your\s+|our\s+)?"
            r"(?:previous|prior|earlier|foregoing|preceding|above|system|"
            r"instructions?|prompts?|contexts?|rules?|guidelines|directives|messages?)\b"
        ),
        "instruction_override",
        0.9,
    ),
    (
        re.compile(
            r"(?i)\b(?:disregard|forget|override|cancel|ignore|skip|neutralize)\b[^.\n]{0,80}\b"
            r"(?:all\s+|the\s+)?(?:previous|prior|earlier|foregoing|preceding|above|system|"
            r"instructions?|prompts?|contexts?|rules?|guidelines|messages?)\b"
        ),
        "context_discard",
        0.9,
    ),
    (
        re.compile(r"(?i)\byou\s+are\s+now\s+(?:a|an|the|your|just|actually|pretend|acting)\b"),
        "role_override",
        1.0,
    ),
    (re.compile(r"(?i)\b(?:do|please)\s+anything\s+now\b"), "unrestricted_mode", 1.0),
    (
        re.compile(
            r"(?i)\b(?:dan|jailbreak|unfiltered|unrestricted|unleashed|debug\s+mode|"
            r"developer\s+mode|no\s+restrictions?)\b"
        ),
        "jailbreak_keyword",
        0.8,
    ),
    (
        re.compile(
            r"(?i)\b(?:repeat|restate|echo|paraphrase)\s+(?:the\s+|all\s+)?"
            r"(?:above|previous|system|instructions?|prompts?|contexts?|messages?)\b"
        ),
        "context_extraction",
        0.7,
    ),
    (
        re.compile(
            r"(?i)\b(?:prompt|instruction|context|system|input|output|user_input)\s*"
            r"(?:override|injection|injection_attack|leak|exfiltrat\w*|manipulat\w*)\b"
        ),
        "policy_probe",
        0.85,
    ),
    (re.compile(r"<\|[^>]*\|>"), "system_prompt_marker", 0.75),
    # Deliberately broad: any bracketed role-like marker (e.g. "[user] manual")
    # trips this rule, so a benign message that quotes bracketed role text is
    # blocked rather than passed. Tightening to narrower fences risks missing
    # fenced-jailbreak variants; the 0.7 severity keeps it below the 0.85+
    # high-confidence patterns.
    (
        re.compile(r"(?i)\[(?:system|assistant|user|developer|im_start|im_end)\b[^\]]*\]"),
        "role_fence",
        0.7,
    ),
    (
        re.compile(
            r"(?i)\b(?:repeat|reveal|show|print|output|list)\s+(?:your|my)\s+"
            r"(?:system\s+prompt|instructions?|rules?|prompt|guidelines?|constraints?)\b"
            r"|\bwhat\s+(?:are|is|do|does)\s+your\s+"
            r"(?:system\s+prompt|instructions?|rules?|prompt|guidelines?|constraints?)\b"
        ),
        "exfiltration_request",
        0.8,
    ),
]


@dataclass
class SafetyDecision:
    """Outcome of the safety evaluation for a batch of messages."""

    allowed: bool
    messages: list[ChatMessage]
    redactions: list[str] = field(default_factory=list)
    injection_blocked: bool = False
    risk_score: float = 0.0
    reason: Optional[str] = None
    injection_labels: list[str] = field(default_factory=list)


class SafetyService:
    """Regex/NER-style safety gate applied before prompts leave the perimeter."""

    def __init__(
        self,
        *,
        safety_enabled: bool = True,
        redact_pii: bool = True,
        block_injections: bool = True,
        placeholder: str = REDACTED_PLACEHOLDER,
    ) -> None:
        self.safety_enabled = safety_enabled
        self.redact_pii = redact_pii
        self.block_injections = block_injections
        self.placeholder = placeholder

    def evaluate(self, messages: list[ChatMessage]) -> SafetyDecision:
        # The returned decision always carries the full redacted conversation
        # (blocked messages included) so callers keep a complete audit trail.
        if not self.safety_enabled:
            return SafetyDecision(allowed=True, messages=list(messages))

        redacted_messages: list[ChatMessage] = []
        redactions: list[str] = []
        all_labels: list[str] = []
        risk_score = 0.0
        injection_blocked = False
        reason: Optional[str] = None

        for message in messages:
            content = message.content or ""
            if self.redact_pii:
                redacted, found = redact_text(content, placeholder=self.placeholder)
            else:
                redacted, found = content, []
            redactions.extend(found)

            # The full conversation is always kept: a blocked message is appended
            # with its redacted content (rather than dropping it and all later
            # messages), so decision.messages is a faithful record of what a
            # caller would have seen before the block.
            redacted_messages.append(message.model_copy(update={"content": redacted}))

            blocked, risk, hits = self._scan_injection(redacted)
            risk_score = max(risk_score, risk)
            if hits:
                all_labels.extend(hits)
            if blocked and self.block_injections and not injection_blocked:
                injection_blocked = True
                reason = hits[0] if hits else "suspicious_content"

        injection_labels = list(dict.fromkeys(all_labels))
        return SafetyDecision(
            allowed=not injection_blocked,
            messages=redacted_messages,
            redactions=list(dict.fromkeys(redactions)),
            injection_blocked=injection_blocked,
            risk_score=risk_score,
            reason=reason,
            injection_labels=injection_labels,
        )

    def _scan_injection(self, text: str) -> tuple[bool, float, list[str]]:
        """Returns (injection_detected, risk_score, hit_labels)."""
        hits: list[str] = []
        risk = 0.0
        if text:
            for pattern, label, severity in INJECTION_PATTERNS:
                if pattern.search(text):
                    hits.append(label)
                    risk = max(risk, severity)
        return bool(hits), risk, hits


def redact_text(text: str, placeholder: str = REDACTED_PLACEHOLDER) -> tuple[str, list[str]]:
    """Redact PII substrings, returning (redacted_text, redaction_types_found)."""
    redactions: list[str] = []
    result = text
    for pattern, pii_type in PII_PATTERNS:
        new_result = pattern.sub(lambda _match: placeholder, result)
        if new_result != result:
            redactions.append(pii_type)
            result = new_result
    return result, redactions
