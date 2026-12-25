"""Conditional, self-correcting LangGraph Reference AI Agent consuming SQL + Hybrid RAG Gateway."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from genai_platform.guardrails.checks import check_output_groundedness
from genai_platform.llm.gateway import LLMProvider, get_llm_provider
from genai_platform.observability.telemetry import TelemetryRecorder


class AgentState(TypedDict, total=False):
    query: str
    active_query: str
    token: str
    intent: Literal["structured_sql", "unstructured_rag", "hybrid", "wait_time"]
    sql_query: str
    sql_rows: list[dict[str, Any]]
    sql_lineage: dict[str, Any]
    wait_time_result: dict[str, Any]
    evidence_items: list[dict[str, Any]]
    raw_answer: str
    final_answer: str
    citations: list[dict[str, Any]]
    groundedness_score: float
    guardrail_passed: bool
    retry_count: int
    llm_usage: dict[str, Any]


AGENT_SYSTEM_PROMPT = (
    "You are an enterprise Reference AI Agent. Answer ONLY using the verified SQL rows "
    "and numbered RAG evidence snippets from the Context Gateway. Cite chunk IDs or SQL sources."
)


def _plan_sql_for_query(query: str) -> str:
    """Map natural-language analytics intent to a safe read-only SQL query."""
    q = query.lower()
    if "billing" in q or "average" in q or "payer" in q:
        return (
            "SELECT p.payer_name, COUNT(v.visit_id) AS visit_count, "
            "ROUND(AVG(v.billing_amount), 2) AS avg_billing "
            "FROM visits v JOIN payers p ON v.payer_id = p.payer_id "
            "GROUP BY p.payer_name ORDER BY visit_count DESC"
        )
    start_match = re.search(r"starting with\s+['\"]?([a-z])['\"]?", q)
    if start_match and "hospital" in q:
        letter = start_match.group(1)
        return (
            f"SELECT hospital_name, hospital_state FROM hospitals "
            f"WHERE LOWER(hospital_name) LIKE '{letter}%' ORDER BY hospital_name"
        )
    if ("list" in q or "which" in q or "name" in q) and "hospital" in q and "each state" not in q:
        return "SELECT hospital_name, hospital_state FROM hospitals ORDER BY hospital_name"
    if "state" in q or "hospital" in q:
        return (
            "SELECT hospital_state, COUNT(hospital_id) AS hospital_count "
            "FROM hospitals GROUP BY hospital_state ORDER BY hospital_count DESC"
        )
    return "SELECT COUNT(*) AS total_visits FROM visits"


def build_reference_agent(
    http_client: Any,
    client_id: str = "reference-agent",
    client_secret: str = "local-agent-secret",
    llm: LLMProvider | None = None,
    telemetry: TelemetryRecorder | None = None,
):
    """Build and compile a conditional, self-correcting LangGraph workflow."""
    llm_provider = llm or get_llm_provider()
    recorder = telemetry or TelemetryRecorder()

    def authenticate(state: AgentState) -> AgentState:
        resp = http_client.post(
            "/auth/token",
            json={"client_id": client_id, "client_secret": client_secret},
        )
        resp.raise_for_status()
        return {
            "token": resp.json()["access_token"],
            "active_query": state["query"],
            "retry_count": 0,
        }

    def classify_intent(state: AgentState) -> AgentState:
        q = state["query"].lower()
        wants_wait = any(kw in q for kw in ("wait time", "shortest wait", "most available"))
        wants_sql = any(
            kw in q
            for kw in (
                "average",
                "count",
                "how many",
                "billing",
                "total",
                "by state",
                "by payer",
                "starting with",
                "hospital name",
                "list hospital",
                "which hospital",
            )
        )
        wants_rag = any(kw in q for kw in ("review", "patient", "say about", "policy", "lineage", "authentication", "gateway"))

        if wants_wait:
            intent: Literal["structured_sql", "unstructured_rag", "hybrid", "wait_time"] = "wait_time"
        elif wants_sql and wants_rag:
            intent = "hybrid"
        elif wants_sql:
            intent = "structured_sql"
        else:
            intent = "unstructured_rag"

        return {
            "intent": intent,
            "sql_query": _plan_sql_for_query(state["query"]) if intent in ("structured_sql", "hybrid") else "",
        }

    def fetch_context(state: AgentState) -> AgentState:
        headers = {"Authorization": f"Bearer {state['token']}"}
        intent = state["intent"]
        sql_rows: list[dict[str, Any]] = []
        sql_lineage: dict[str, Any] = {}
        evidence_items: list[dict[str, Any]] = []
        wait_time_result: dict[str, Any] = {}

        if intent == "wait_time":
            matches = re.findall(
                r"\b(?:at|for)\s+([A-Za-z0-9,\s&-]+?)(?:\s+hospital|\?|$)",
                state["query"],
                re.IGNORECASE,
            )
            hospital_arg = matches[-1].strip() if matches and "shortest" not in state["query"].lower() else None
            wt_resp = http_client.post(
                "/v1/tools/wait-times",
                headers=headers,
                json={"hospital": hospital_arg},
            )
            wt_resp.raise_for_status()
            wait_time_result = wt_resp.json()

        if intent in ("structured_sql", "hybrid") and state.get("sql_query"):
            sql_resp = http_client.post(
                "/v1/context/sql",
                headers=headers,
                json={"sql": state["sql_query"], "limit": 10},
            )
            sql_resp.raise_for_status()
            sql_data = sql_resp.json()
            sql_rows = sql_data.get("rows", [])
            sql_lineage = {
                "policy_applied": sql_data.get("policy_applied"),
                **sql_data.get("lineage_provenance", {}),
            }

        if intent in ("unstructured_rag", "hybrid"):
            rag_resp = http_client.post(
                "/v1/context/query",
                headers=headers,
                json={"query": state["active_query"], "top_k": 4},
            )
            rag_resp.raise_for_status()
            evidence_items = rag_resp.json().get("results", [])

        return {
            "sql_rows": sql_rows,
            "sql_lineage": sql_lineage,
            "evidence_items": evidence_items,
            "wait_time_result": wait_time_result,
        }

    def synthesize(state: AgentState) -> AgentState:
        items = state.get("evidence_items", [])
        sql_rows = state.get("sql_rows", [])
        wait_res = state.get("wait_time_result", {})

        lines: list[str] = []
        citations: list[dict[str, Any]] = []

        if wait_res:
            lines.append(f"[tool:wait_times] {json.dumps(wait_res)}")
            citations.append(
                {
                    "type": "tool",
                    "tool": "wait_times",
                    "hospital": wait_res.get("hospital", ""),
                    "policy_applied": wait_res.get("policy_applied", ""),
                }
            )

        if sql_rows:
            sql_preview = json.dumps(sql_rows[:5])
            lines.append(f"[sql:{','.join(state.get('sql_lineage', {}).get('source_tables', []))}] {sql_preview}")
            citations.append(
                {
                    "type": "sql",
                    "source_tables": state.get("sql_lineage", {}).get("source_tables", []),
                    "result_hash": state.get("sql_lineage", {}).get("result_hash", ""),
                    "policy_applied": state.get("sql_lineage", {}).get("policy_applied", ""),
                }
            )

        for item in items:
            lines.append(
                f"[{item['chunk_id']}] (source={item['lineage_provenance']['source']}): {item['evidence']}"
            )
            citations.append(
                {
                    "type": "rag",
                    "chunk_id": item["chunk_id"],
                    "source": item["lineage_provenance"]["source"],
                    "doc_id": item["lineage_provenance"]["doc_id"],
                    "score": item["scores"]["rrf"],
                }
            )

        user_prompt = f"Question: {state['query']}\n\nContext Evidence:\n" + "\n".join(lines)
        llm_resp = llm_provider.generate(AGENT_SYSTEM_PROMPT, user_prompt, temperature=0.1)

        return {
            "raw_answer": llm_resp.content,
            "citations": citations,
            "llm_usage": {
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
                "estimated_cost_usd": llm_resp.estimated_cost_usd,
                "latency_ms": llm_resp.latency_ms,
            },
        }

    def verify_or_retry(state: AgentState) -> AgentState:
        evidence_texts = [item["evidence"] for item in state.get("evidence_items", [])]
        if state.get("sql_rows"):
            evidence_texts.append(json.dumps(state["sql_rows"]))
        if state.get("wait_time_result"):
            evidence_texts.append(json.dumps(state["wait_time_result"]))

        guard = check_output_groundedness(state.get("raw_answer", ""), evidence_texts)
        usage = state.get("llm_usage", {})
        recorder.record(
            operation="reference_agent_qa",
            provider=usage.get("provider", "mock"),
            model=usage.get("model", "local-mock-llm"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            estimated_cost_usd=usage.get("estimated_cost_usd", 0.0),
            latency_ms=usage.get("latency_ms", 0.0),
            groundedness_score=guard.groundedness_score,
            guardrail_passed=guard.passed,
            metadata={
                "query": state["query"],
                "intent": state.get("intent"),
                "retry_count": state.get("retry_count", 0),
                "citations": len(state.get("citations", [])),
            },
        )
        return {
            "final_answer": guard.sanitized_text,
            "groundedness_score": guard.groundedness_score,
            "guardrail_passed": guard.passed,
        }

    def rewrite_query(state: AgentState) -> AgentState:
        keywords = re.findall(r"[A-Za-z0-9_-]{4,}", state["active_query"])
        broadened = " ".join(keywords[:5]) if keywords else state["query"]
        return {
            "active_query": broadened,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def route_after_verify(state: AgentState) -> Literal["rewrite_query", "__end__"]:
        if not state.get("guardrail_passed", False) and state.get("retry_count", 0) < 1:
            return "rewrite_query"
        return "__end__"

    graph = StateGraph(AgentState)
    graph.add_node("authenticate", authenticate)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("fetch_context", fetch_context)
    graph.add_node("synthesize", synthesize)
    graph.add_node("verify_or_retry", verify_or_retry)
    graph.add_node("rewrite_query", rewrite_query)

    graph.add_edge(START, "authenticate")
    graph.add_edge("authenticate", "classify_intent")
    graph.add_edge("classify_intent", "fetch_context")
    graph.add_edge("fetch_context", "synthesize")
    graph.add_edge("synthesize", "verify_or_retry")
    graph.add_conditional_edges(
        "verify_or_retry",
        route_after_verify,
        {"rewrite_query": "rewrite_query", "__end__": END},
    )
    graph.add_edge("rewrite_query", "fetch_context")

    return graph.compile()
