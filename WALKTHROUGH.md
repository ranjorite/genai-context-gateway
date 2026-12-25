# Step-by-Step Walkthrough: GenAI Context Gateway & Reference AI Agent

This guide walks through `genai_context_platform/` in five clear steps—combining the clean **Hospital System** domain from Real Python with enterprise **GenAI Context Gateway** requirements (JWT/ABAC security, semantic enrichment, lineage/provenance, guardrails, telemetry, and model-agnostic LLM routing).

---

## Step 1: Understand the Business Problem & Dataset

Hospital operations teams need one governed AI interface to answer three types of questions across disconnected data:
1. **Structured operational metrics** (`hospitals.csv`, `payers.csv`, `physicians.csv`, `visits.csv`) — e.g., *"What is the average billing amount by payer?"*
2. **Unstructured patient experiences** (`reviews.csv`) — e.g., *"What do patient reviews say about Wallace-Hamilton hospital?"*
3. **Live operational tools** — e.g., *"What is the current wait time at Wallace-Hamilton?"*

Every answer must **cite its source**, **preserve row/chunk lineage**, **protect PII**, and **enforce role/state access policies**.

---

## Step 2: Storage, Knowledge Graph & Lineage

Data is indexed into two complementary stores:
- **Hybrid Context Store** ([store.py](src/genai_platform/rag/store.py)): Chunks unstructured reviews and policy documents, computes SHA-256 `content_hash` + `Provenance` (`doc_id`, `source`, `chunk_index`, `ingested_at`), and combines dense cosine similarity ([embeddings.py](src/genai_platform/rag/embeddings.py)) with **BM25** via Reciprocal Rank Fusion (RRF), plus a local Knowledge Graph.
- **Read-Only SQL Store** ([sql_store.py](src/genai_platform/rag/sql_store.py)): Loads structured CSVs into SQLite, blocks all write/DDL SQL (`DROP`, `DELETE`, `INSERT`, `;`), and enforces **ABAC `allowed_states` filtering** from JWT claims.
- **Optional Neo4j Adapter** ([neo4j_store.py](src/genai_platform/rag/neo4j_store.py)): Provides read-only Cypher execution (`MATCH`/`RETURN` only) when Neo4j is running via `docker-compose.yml`.

---

## Step 3: Semantic Enrichment, Guardrails & Conditional LangGraph Agent

- **Semantic Enrichment Agent** ([enrichment.py](src/genai_platform/agents/enrichment.py)): Generates `business_description`, `synonyms`, `relationship_scores`, and `sensitivity_tags` (`PHI:PATIENT_CONTEXT`, `CONFIDENTIAL:FINANCIAL`, `PII:EMAIL`, `PII:PHONE`).
- **Model-Agnostic LLM Gateway** ([gateway.py](src/genai_platform/llm/gateway.py)): Unified `LLMProvider` protocol supporting `mock` (offline CI), `openai_compatible` (OpenAI, Ollama, vLLM, LiteLLM), and `bedrock` (Amazon Bedrock Converse API).
- **Guardrails** ([checks.py](src/genai_platform/guardrails/checks.py)): Blocks prompt-injection attempts, redacts PII, and scores output groundedness.
- **Wait Times Tool** ([wait_times.py](src/tools/../tools/wait_times.py)): Custom Python tool returning ABAC-scoped wait times for authorized hospitals.
- **LangGraph Reference Agent** ([reference_agent.py](src/genai_platform/agents/reference_agent.py)): Conditional `StateGraph` (`authenticate` → `classify_intent` → `fetch_context` → `synthesize` → `verify_or_retry` with a `rewrite_query` retry loop).

---

## Step 4: JWT-Protected FastAPI Context Gateway & Chat UI

- **Auth & ABAC** ([auth.py](src/genai_platform/gateway/auth.py)): Issues HS256 JWTs at `POST /auth/token` carrying `scopes` and `allowed_states` (`admin-cli` = all states; `co-analyst` = `CO` only).
- **API Endpoints** ([app.py](src/genai_platform/gateway/app.py)):
  - `GET /` — Built-in Web Chat UI ([chat_ui.py](src/genai_platform/gateway/chat_ui.py))
  - `POST /v1/ingest` — Requires `context:write`
  - `POST /v1/context/query` — Hybrid RAG with ABAC filtering & provenance
  - `POST /v1/context/sql` — Read-only SQL with ABAC filtering & `result_hash`
  - `POST /v1/tools/wait-times` — Wait times tool with ABAC filtering
  - `POST /v1/agent/ask` — Invokes the LangGraph Reference AI Agent
  - `GET /v1/metrics` — Token usage, cost, latency, and groundedness summary ([telemetry.py](src/genai_platform/observability/telemetry.py))

---

## Step 5: Run Locally, Validate QA, or Launch With Docker Compose

### Option A: Run Locally (Fastest)
```powershell
cd genai_context_platform
.venv\Scripts\python.exe -m pytest -v
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe scripts/ingest_hospital_data.py
.venv\Scripts\uvicorn.exe genai_platform.gateway.app:app --reload --port 8000
```
Open `http://127.0.0.1:8000/` for the Chat UI (or `/docs` for Swagger).

### Option B: Run With Docker Compose (Gateway + Neo4j)
```powershell
docker compose up --build
```
*(Stop any other service using port `8000` or `7474`/`7687` first.)*
