# GenAI Context Gateway, Semantic Enrichment & Reference AI Agent

Local-first, cloud-ready implementation of an enterprise GenAI platform featuring:

- **FastAPI Context Gateway** (`/v1/ingest`, `/v1/context/query`, `/v1/metrics`) secured with **JWT / OAuth 2.0 Bearer auth** (`/auth/token`)
- **Hybrid RAG** combining dense vector similarity + BM25 via Reciprocal Rank Fusion (RRF), returning **evidence, lineage, and provenance** (`doc_id`, `source`, `chunk_id`, `content_hash`, `ingested_at`)
- **Semantic Enrichment Agent** generating `business_description`, `synonyms`, and `relationship_scores` and populating a lightweight **Knowledge Graph**
- **Model-Agnostic LLM Gateway** (`mock`, `openai_compatible` for Ollama/vLLM/LiteLLM, and `bedrock` for Amazon Bedrock)
- **Guardrails** for prompt-injection blocking, PII redaction, and output groundedness scoring
- **LangGraph Reference AI Agent** consuming the authenticated Context Gateway
- **Observability & Telemetry** recording token usage, estimated cost, latency, and groundedness (JSONL + optional MLflow)

## Quickstart (Local)

```powershell
cd genai_context_platform
uv sync
uv run pytest
uv run python scripts/run_local_demo.py
```

Run the live FastAPI server:

```powershell
uv run uvicorn genai_platform.gateway.app:app --reload --port 8000
```

## Cloud Migration Path (AWS)

| Component | Local Default | Cloud Target |
|---|---|---|
| LLM Gateway | `mock` / `openai_compatible` | `LLM_PROVIDER=bedrock` (Amazon Bedrock Converse API) |
| Vector + BM25 | `HybridContextStore` (JSON + NumPy + BM25) | Amazon OpenSearch Service (Hybrid k-NN + BM25) |
| Document Source | Local / API payload | Amazon S3 + AWS Glue |
| Auth | Local HS256 JWT (`/auth/token`) | Amazon Cognito / Entra ID OAuth 2.0 JWKS |
| Runtime | `uvicorn` / `Dockerfile` | AWS ECS / EKS / AWS Lambda |
| Telemetry | `./data/traces.jsonl` + optional MLflow | MLflow Tracking Server + AWS CloudWatch |
