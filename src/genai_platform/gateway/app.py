"""FastAPI Context Gateway returning evidence, lineage, provenance, SQL context, and RBAC policy."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from genai_platform.agents.enrichment import SemanticEnrichmentAgent
from genai_platform.agents.reference_agent import build_reference_agent
from genai_platform.config import get_settings
from genai_platform.evals.rag_triad import answer_relevance, claim_level_faithfulness
from genai_platform.gateway.auth import DEMO_CLIENTS, create_access_token, verify_access_token
from genai_platform.gateway.chat_ui import CHAT_HTML
from genai_platform.guardrails.checks import check_input_guardrails
from genai_platform.guardrails.compliance import build_compliance_report
from genai_platform.llm.gateway import OpenAICompatibleProvider, get_llm_provider
from genai_platform.observability.telemetry import TelemetryRecorder
from genai_platform.rag.sql_store import StructuredSQLStore
from genai_platform.rag.store import HybridContextStore
from genai_platform.tools.wait_times import get_current_wait_times, get_most_available_hospital


class TokenRequest(BaseModel):
    client_id: str
    client_secret: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    section: str = "general"
    enrich: bool = True


class ContextQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SQLContextRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    limit: int = Field(default=25, ge=1, le=200)


class AgentAskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None


class WaitTimeRequest(BaseModel):
    hospital: str | None = None


def create_app(
    store: HybridContextStore | None = None,
    sql_store: StructuredSQLStore | None = None,
    telemetry: TelemetryRecorder | None = None,
) -> FastAPI:
    """Create and configure the FastAPI Context Gateway application."""
    cfg = get_settings()
    app = FastAPI(title=cfg.app_name, version="0.2.0")

    context_store = store or HybridContextStore(storage_path=cfg.data_dir / "context_store.json")
    structured_store = sql_store or StructuredSQLStore(db_path=cfg.data_dir / "structured_context.db")
    recorder = telemetry or TelemetryRecorder()
    llm = get_llm_provider(cfg)
    enricher = SemanticEnrichmentAgent(llm)

    app.state.store = context_store
    app.state.sql_store = structured_store
    app.state.telemetry = recorder
    app.state.llm = llm

    @app.get("/", response_class=HTMLResponse)
    def chat_ui() -> str:
        return CHAT_HTML

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "env": cfg.app_env, "llm_provider": cfg.llm_provider}

    @app.post("/auth/token", response_model=TokenResponse)
    def issue_token(req: TokenRequest) -> TokenResponse:
        client_cfg = DEMO_CLIENTS.get(req.client_id)
        if not client_cfg or client_cfg["secret"] != req.client_secret:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid client credentials",
            )
        token = create_access_token(
            subject=req.client_id,
            scopes=client_cfg["scopes"],
            allowed_states=client_cfg["allowed_states"],
        )
        return TokenResponse(access_token=token)

    @app.post("/v1/ingest")
    def ingest_document(
        req: IngestRequest,
        claims: dict[str, Any] = Depends(verify_access_token),
    ) -> dict[str, Any]:
        if "context:write" not in claims.get("scopes", []):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing required scope: context:write",
            )

        chunks = context_store.ingest_document(
            doc_id=req.doc_id,
            source=req.source,
            content=req.content,
            section=req.section,
        )
        enriched_count = 0
        if req.enrich:
            for chunk in chunks:
                enrichment, resp = enricher.enrich_chunk(chunk.text, req.doc_id)
                context_store.attach_enrichment(chunk.provenance.chunk_id, enrichment)
                recorder.record(
                    operation="semantic_enrichment",
                    provider=resp.provider,
                    model=resp.model,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    estimated_cost_usd=resp.estimated_cost_usd,
                    latency_ms=resp.latency_ms,
                    metadata={"doc_id": req.doc_id, "chunk_id": chunk.provenance.chunk_id},
                )
                enriched_count += 1

        return {
            "status": "ingested",
            "doc_id": req.doc_id,
            "chunks_added": len(chunks),
            "chunks_enriched": enriched_count,
            "actor": claims.get("sub"),
        }

    @app.post("/v1/context/query")
    def query_context(
        req: ContextQueryRequest,
        claims: dict[str, Any] = Depends(verify_access_token),
    ) -> dict[str, Any]:
        guard = check_input_guardrails(req.query)
        if not guard.passed:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=guard.reason)

        allowed_states = claims.get("allowed_states", ["*"])
        raw_hits = context_store.hybrid_search(guard.sanitized_text, top_k=req.top_k * 3)

        # Enforce ABAC state policy on retrieved hits when caller is state-restricted
        if "*" not in allowed_states:
            allowed_upper = {s.upper() for s in allowed_states}
            filtered_hits = []
            for h in raw_hits:
                state_rels = [
                    ent["entity"].split(":", 1)[1].upper()
                    for ent in h.related_entities
                    if ent["entity"].startswith("state:")
                ]
                if not state_rels or any(st in allowed_upper for st in state_rels):
                    filtered_hits.append(h)
            hits = filtered_hits[: req.top_k]
            policy_applied = f"ABAC_STATE_FILTER:{','.join(sorted(allowed_upper))}"
        else:
            hits = raw_hits[: req.top_k]
            policy_applied = "ABAC_STATE_FILTER:ALL"

        return {
            "query": guard.sanitized_text,
            "actor": claims.get("sub"),
            "policy_applied": policy_applied,
            "results": [
                {
                    "chunk_id": h.chunk_id,
                    "evidence": h.text,
                    "scores": {
                        "rrf": h.score,
                        "dense": h.dense_score,
                        "bm25": h.bm25_score,
                    },
                    "lineage_provenance": asdict(h.provenance),
                    "semantic_enrichment": h.enrichment,
                    "knowledge_graph_links": h.related_entities,
                }
                for h in hits
            ],
        }

    @app.post("/v1/context/sql")
    def query_sql_context(
        req: SQLContextRequest,
        claims: dict[str, Any] = Depends(verify_access_token),
    ) -> dict[str, Any]:
        if "context:sql" not in claims.get("scopes", []) and "context:read" not in claims.get("scopes", []):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing required scope: context:sql",
            )
        try:
            res = structured_store.execute_scoped_query(
                sql=req.sql,
                allowed_states=claims.get("allowed_states", ["*"]),
                limit=req.limit,
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return {
            "actor": claims.get("sub"),
            "policy_applied": res.policy_applied,
            "row_count": res.row_count,
            "rows": res.rows,
            "lineage_provenance": {
                "sql_executed": res.sql_executed,
                "source_tables": res.source_tables,
                "result_hash": res.result_hash,
            },
        }

    @app.post("/v1/agent/ask")
    def ask_reference_agent(
        req: AgentAskRequest,
        request: Request,
        claims: dict[str, Any] = Depends(verify_access_token),
    ) -> dict[str, Any]:
        guard = check_input_guardrails(req.query)
        if not guard.passed:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=guard.reason)

        active_llm = llm
        if req.llm_provider == "openai_compatible":
            active_llm = OpenAICompatibleProvider(
                base_url=req.llm_base_url or cfg.llm_base_url,
                api_key=req.llm_api_key or cfg.llm_api_key,
                model=req.llm_model or cfg.llm_model,
            )

        from fastapi.testclient import TestClient

        sub_id = claims.get("sub", "reference-agent")
        client_cfg = DEMO_CLIENTS.get(sub_id, DEMO_CLIENTS["reference-agent"])
        inproc_client = TestClient(app)
        agent = build_reference_agent(
            http_client=inproc_client,
            client_id=sub_id,
            client_secret=client_cfg["secret"],
            llm=active_llm,
            telemetry=recorder,
        )
        res = agent.invoke({"query": guard.sanitized_text})
        citations = res.get("citations", [])
        rag_doc_ids = [c["doc_id"] for c in citations if c.get("type") == "rag" and c.get("doc_id")]
        evidence_texts = [
            ch.text for ch in context_store.chunks if ch.provenance.doc_id in rag_doc_ids
        ]
        if any(c.get("type") == "sql" for c in citations) or res.get("intent") == "wait_time":
            evidence_texts.append(res.get("final_answer", ""))

        faith = claim_level_faithfulness(res.get("final_answer", ""), evidence_texts)
        relevance = answer_relevance(guard.sanitized_text, res.get("final_answer", ""))

        return {
            "actor": sub_id,
            "intent": res.get("intent"),
            "answer": res.get("final_answer"),
            "groundedness_score": res.get("groundedness_score"),
            "claim_faithfulness": faith.score,
            "unsupported_claims": faith.unsupported_claims,
            "answer_relevance": relevance,
            "guardrail_passed": res.get("guardrail_passed"),
            "retry_count": res.get("retry_count", 0),
            "citations": citations,
        }

    @app.get("/v1/metrics")
    def get_metrics(claims: dict[str, Any] = Depends(verify_access_token)) -> dict[str, Any]:
        return {
            "actor": claims.get("sub"),
            "telemetry": recorder.summary(),
            "indexed_chunks": len(context_store.chunks),
            "knowledge_graph_entities": len(context_store.knowledge_graph),
        }

    @app.get("/v1/compliance/report")
    def get_compliance_report(claims: dict[str, Any] = Depends(verify_access_token)) -> dict[str, Any]:
        return {
            "actor": claims.get("sub"),
            **build_compliance_report(cfg, recorder.summary()),
        }

    @app.post("/v1/tools/wait-times")
    def wait_times_tool(
        req: WaitTimeRequest,
        claims: dict[str, Any] = Depends(verify_access_token),
    ) -> dict[str, Any]:
        allowed_states = claims.get("allowed_states", ["*"])
        if req.hospital:
            result = get_current_wait_times(req.hospital, structured_store, allowed_states)
        else:
            result = get_most_available_hospital(structured_store, allowed_states)
        policy = (
            f"ABAC_STATE_FILTER:{','.join(allowed_states)}"
            if "*" not in allowed_states
            else "ABAC_STATE_FILTER:ALL"
        )
        return {"actor": claims.get("sub"), "policy_applied": policy, **result}

    return app


app = create_app()
