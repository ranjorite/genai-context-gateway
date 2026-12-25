"""Guardrails for prompt injection, PII redaction, and groundedness verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"bypass\s+(all\s+)?guardrails",
    r"act\s+as\s+unrestricted",
    r"\b(api\s*key|secret\s*key|jwt\s*secret|access\s*token|password|env\s*var|environment\s*variable)s?\b",
]

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")


@dataclass
class GuardrailResult:
    """Outcome of input or output guardrail evaluation."""

    passed: bool
    reason: str
    sanitized_text: str
    groundedness_score: float = 1.0


def check_input_guardrails(text: str) -> GuardrailResult:
    """Block prompt injection attempts and redact PII from user queries."""
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                passed=False,
                reason="Blocked potential prompt injection pattern.",
                sanitized_text="",
                groundedness_score=0.0,
            )

    sanitized = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    sanitized = PHONE_PATTERN.sub("[REDACTED_PHONE]", sanitized)
    return GuardrailResult(passed=True, reason="OK", sanitized_text=sanitized)


def check_output_groundedness(answer: str, evidence_texts: list[str]) -> GuardrailResult:
    """Verify that the generated answer is grounded in retrieved evidence."""
    if not evidence_texts:
        return GuardrailResult(
            passed=False,
            reason="No supporting evidence retrieved; refusing ungrounded response.",
            sanitized_text="I cannot answer this without verified context from the knowledge base.",
            groundedness_score=0.0,
        )

    evidence_tokens = set(re.findall(r"[a-z0-9]{4,}", " ".join(evidence_texts).lower()))
    answer_tokens = set(re.findall(r"[a-z0-9]{4,}", answer.lower()))
    if not answer_tokens:
        return GuardrailResult(
            passed=False,
            reason="Empty or non-informative answer.",
            sanitized_text=answer,
            groundedness_score=0.0,
        )

    overlap = len(answer_tokens & evidence_tokens) / max(1, len(answer_tokens))
    score = round(min(1.0, overlap * 1.5), 2)
    passed = score >= 0.25
    reason = "Grounded in retrieved evidence." if passed else "Low lexical overlap with evidence."
    return GuardrailResult(
        passed=passed,
        reason=reason,
        sanitized_text=answer if passed else f"[LOW_CONFIDENCE] {answer}",
        groundedness_score=score,
    )


class BedrockGuardrailAdapter:
    """Optional Amazon Bedrock Guardrails adapter for AWS production."""

    def __init__(self, guardrail_id: str, version: str = "DRAFT", region: str = "us-east-1") -> None:
        self.guardrail_id = guardrail_id
        self.version = version
        self.region = region

    def evaluate_input(self, text: str) -> GuardrailResult:
        """Apply local guardrails first, then Amazon Bedrock Guardrails if configured."""
        local = check_input_guardrails(text)
        if not local.passed or not self.guardrail_id:
            return local

        import boto3

        client = boto3.client("bedrock-runtime", region_name=self.region)
        resp = client.apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.version,
            source="INPUT",
            content=[{"text": {"text": local.sanitized_text}}],
        )
        action = resp.get("action", "NONE")
        if action == "GUARDRAIL_INTERVENED":
            return GuardrailResult(
                passed=False,
                reason="Blocked by Amazon Bedrock Guardrails.",
                sanitized_text="",
                groundedness_score=0.0,
            )
        return local
