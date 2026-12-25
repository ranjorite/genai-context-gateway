"""Model-agnostic LLM Gateway with local mock, OpenAI-compatible, and AWS Bedrock adapters."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from genai_platform.config import Settings, get_settings


# Approximate cost per 1K tokens (USD) for observability estimation
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "local-mock-llm": (0.0, 0.0),
    "gpt-4o-mini": (0.00015, 0.0006),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": (0.003, 0.015),
    "amazon.nova-lite-v1:0": (0.00006, 0.00024),
}


@dataclass
class LLMResponse:
    """Standardized response returned by any LLM backend."""

    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class LLMProvider(Protocol):
    """Protocol for model-agnostic LLM backends."""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        """Generate a completion given system and user prompts."""
        ...


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1K.get(model, (0.0005, 0.0015))
    return round((prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6)


class MockLLMProvider:
    """Deterministic local LLM provider for offline dev, testing, and CI."""

    def __init__(self, model: str = "local-mock-llm") -> None:
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        start = time.perf_counter()
        prompt_tokens = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)

        # Structured response when asked for semantic enrichment JSON
        if "business_description" in system_prompt or "synonyms" in system_prompt:
            terms = re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", user_prompt)
            unique_terms = list(dict.fromkeys(terms))[:5]
            payload = {
                "business_description": f"Enterprise domain concept covering {', '.join(unique_terms[:3]) or 'core data governance'}.",
                "synonyms": unique_terms[:3] or ["governance", "policy", "control"],
                "relationship_scores": {
                    term: round(0.9 - idx * 0.1, 2) for idx, term in enumerate(unique_terms[:3])
                },
            }
            content = json.dumps(payload)
        else:
            # Grounded synthesis from provided context lines
            evidence_lines = [
                line.strip()
                for line in user_prompt.splitlines()
                if line.strip().startswith("[") and "]" in line
            ]
            if evidence_lines:
                joined = " ".join(evidence_lines[:3])
                content = f"Based on the verified context: {joined}"
            else:
                content = "Insufficient verified context found to answer this request."

        completion_tokens = _estimate_tokens(content)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return LLMResponse(
            content=content,
            model=self.model,
            provider="mock",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )


class OpenAICompatibleProvider:
    """Adapter for Ollama, vLLM, LiteLLM, or OpenAI-compatible gateways."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "local-key"
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        start = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", _estimate_tokens(system_prompt + user_prompt))
        completion_tokens = usage.get("completion_tokens", _estimate_tokens(content))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return LLMResponse(
            content=content,
            model=self.model,
            provider="openai_compatible",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=_estimate_cost(self.model, prompt_tokens, completion_tokens),
        )


class BedrockLLMProvider:
    """Adapter for Amazon Bedrock Converse API (activated when deployed to AWS)."""

    def __init__(self, model: str, region: str = "us-east-1") -> None:
        self.model = model
        self.region = region

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        import boto3  # Imported lazily so local runs need no AWS SDK

        start = time.perf_counter()
        client = boto3.client("bedrock-runtime", region_name=self.region)
        response = client.converse(
            modelId=self.model,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"temperature": temperature, "maxTokens": 1024},
        )
        content = response["output"]["message"]["content"][0]["text"]
        usage = response.get("usage", {})
        prompt_tokens = usage.get("inputTokens", _estimate_tokens(system_prompt + user_prompt))
        completion_tokens = usage.get("outputTokens", _estimate_tokens(content))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return LLMResponse(
            content=content,
            model=self.model,
            provider="bedrock",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=_estimate_cost(self.model, prompt_tokens, completion_tokens),
        )


def _build_single_provider(provider_name: str, cfg: Settings) -> LLMProvider:
    if provider_name == "openai_compatible":
        return OpenAICompatibleProvider(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    if provider_name == "bedrock":
        return BedrockLLMProvider(cfg.llm_model, cfg.aws_region)
    return MockLLMProvider(cfg.llm_model)


class FallbackLLMProvider:
    """Resilient gateway wrapper that falls back to a secondary provider on failure."""

    def __init__(self, primary: LLMProvider, fallback: LLMProvider) -> None:
        self.primary = primary
        self.fallback = fallback

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        try:
            return self.primary.generate(system_prompt, user_prompt, temperature=temperature)
        except Exception:
            return self.fallback.generate(system_prompt, user_prompt, temperature=temperature)


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Factory returning the configured model-agnostic LLM provider with optional fallback."""
    cfg = settings or get_settings()
    primary = _build_single_provider(cfg.llm_provider, cfg)
    if cfg.fallback_llm_provider and cfg.fallback_llm_provider != cfg.llm_provider:
        fallback = _build_single_provider(cfg.fallback_llm_provider, cfg)
        return FallbackLLMProvider(primary=primary, fallback=fallback)
    return primary
