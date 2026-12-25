"""RAG Triad evaluation & claim-level hallucination detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class FaithfulnessResult:
    """Claim-level hallucination evaluation result."""

    score: float
    total_claims: int
    supported_claims: int
    unsupported_claims: list[str]


def context_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """Fraction of expected ground-truth documents retrieved in top-K."""
    if not expected_doc_ids:
        return 1.0
    retrieved_set = set(retrieved_doc_ids)
    hits = sum(1 for doc_id in expected_doc_ids if doc_id in retrieved_set)
    return round(hits / len(expected_doc_ids), 3)


def mean_reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant retrieved document."""
    if not expected_doc_ids:
        return 1.0
    expected_set = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return round(1.0 / rank, 3)
    return 0.0


def claim_level_faithfulness(answer: str, evidence_texts: list[str]) -> FaithfulnessResult:
    """Decompose answer into atomic claims and verify each against retrieved evidence."""
    if not evidence_texts:
        return FaithfulnessResult(score=0.0, total_claims=1, supported_claims=0, unsupported_claims=[answer])

    # Split into sentence-level claims, ignoring short boilerplate prefixes
    raw_claims = [
        c.strip()
        for c in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(re.findall(r"[a-zA-Z0-9]{4,}", c)) >= 2
    ]
    if not raw_claims:
        return FaithfulnessResult(score=0.0, total_claims=0, supported_claims=0, unsupported_claims=[])

    evidence_tokens = set(re.findall(r"[a-z0-9]{4,}", " ".join(evidence_texts).lower()))
    supported = 0
    unsupported: list[str] = []

    for claim in raw_claims:
        claim_tokens = set(re.findall(r"[a-z0-9]{4,}", claim.lower()))
        overlap = len(claim_tokens & evidence_tokens) / max(1, len(claim_tokens))
        if overlap >= 0.35:
            supported += 1
        else:
            unsupported.append(claim)

    score = round(supported / len(raw_claims), 3)
    return FaithfulnessResult(
        score=score,
        total_claims=len(raw_claims),
        supported_claims=supported,
        unsupported_claims=unsupported,
    )


def answer_relevance(query: str, answer: str, expected_keywords: list[str] | None = None) -> float:
    """Measure alignment between user query / expected concepts and generated answer."""
    answer_lower = answer.lower()
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        return round(hits / len(expected_keywords), 3)

    q_tokens = set(re.findall(r"[a-z0-9]{4,}", query.lower()))
    a_tokens = set(re.findall(r"[a-z0-9]{4,}", answer_lower))
    if not q_tokens:
        return 1.0
    return round(min(1.0, len(q_tokens & a_tokens) / max(1, len(q_tokens)) * 1.25), 3)


def evaluate_rag_triad(
    query: str,
    answer: str,
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    evidence_texts: list[str],
    expected_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Compute full RAG Triad metrics (Recall@K, MRR, Claim Faithfulness, Answer Relevance)."""
    recall = context_recall_at_k(retrieved_doc_ids, expected_doc_ids)
    mrr = mean_reciprocal_rank(retrieved_doc_ids, expected_doc_ids)
    faith = claim_level_faithfulness(answer, evidence_texts)
    relevance = answer_relevance(query, answer, expected_keywords)
    return {
        "context_recall_at_k": recall,
        "mrr": mrr,
        "claim_faithfulness": faith.score,
        "total_claims": faith.total_claims,
        "supported_claims": faith.supported_claims,
        "unsupported_claims": faith.unsupported_claims,
        "answer_relevance": relevance,
    }
