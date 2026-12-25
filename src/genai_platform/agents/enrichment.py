"""Semantic Enrichment Agent: business descriptions, synonyms, relationships, and sensitivity tags."""

from __future__ import annotations

import json
import re
from typing import Any

from genai_platform.llm.gateway import LLMProvider, LLMResponse


ENRICHMENT_SYSTEM_PROMPT = (
    "You are a Semantic Enrichment Agent. Given a technical or business text chunk, "
    "return ONLY valid JSON with keys: "
    '"business_description" (string), '
    '"synonyms" (list of up to 5 strings), '
    '"relationship_scores" (object mapping related concept names to float scores 0.0-1.0).'
)


def detect_sensitivity_tags(text: str) -> list[str]:
    """Classify chunk sensitivity for downstream Context Gateway governance."""
    tags: list[str] = []
    lowered = text.lower()
    if re.search(r"\bpatient\b|\bpatient_name\b|\bdob\b", lowered):
        tags.append("PHI:PATIENT_CONTEXT")
    if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text):
        tags.append("PII:EMAIL")
    if re.search(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", text):
        tags.append("PII:PHONE")
    if re.search(r"\bbilling\b|\bsalary\b|\bpayer\b", lowered):
        tags.append("CONFIDENTIAL:FINANCIAL")
    return tags or ["INTERNAL:GENERAL"]


class SemanticEnrichmentAgent:
    """Enriches ingested chunks with business descriptions, synonyms, relationships, and sensitivity tags."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def enrich_chunk(self, text: str, doc_id: str) -> tuple[dict[str, Any], LLMResponse]:
        """Run LLM semantic enrichment and sensitivity tagging on a single chunk."""
        user_prompt = f"Document ID: {doc_id}\nChunk:\n{text}"
        resp = self.llm.generate(ENRICHMENT_SYSTEM_PROMPT, user_prompt, temperature=0.0)
        try:
            parsed = json.loads(resp.content)
        except json.JSONDecodeError:
            parsed = {
                "business_description": resp.content[:240],
                "synonyms": [],
                "relationship_scores": {},
            }
        parsed["sensitivity_tags"] = detect_sensitivity_tags(text)
        return parsed, resp
