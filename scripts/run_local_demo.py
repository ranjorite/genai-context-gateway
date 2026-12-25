"""End-to-end local demonstration of the Context Gateway + Semantic Enrichment + LangGraph Agent."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from genai_platform.agents.reference_agent import build_reference_agent
from genai_platform.gateway.app import create_app


def main() -> None:
    app = create_app()
    client = TestClient(app)

    # 1. Authenticate as admin to ingest sample enterprise documents
    token_resp = client.post(
        "/auth/token",
        json={"client_id": "admin-cli", "client_secret": "local-admin-secret"},
    )
    token = token_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    sample_docs = [
        {
            "doc_id": "cdmc-lineage-policy",
            "source": "s3://enterprise-governance/cdmc_lineage_v1.pdf",
            "section": "Data Lineage & Provenance",
            "content": (
                "All enterprise AI pipelines must record data lineage, source provenance, "
                "and cryptographic content hashes for every retrieved document chunk. "
                "Sensitive PII fields must be redacted before LLM inference."
            ),
        },
        {
            "doc_id": "bedrock-gateway-arch",
            "source": "s3://platform-architecture/llm_gateway_spec.md",
            "section": "Model-Agnostic Gateway",
            "content": (
                "The Context Gateway uses FastAPI with JWT OAuth 2.0 authentication and "
                "routes inference requests through a model-agnostic adapter supporting "
                "local OpenAI-compatible endpoints and Amazon Bedrock in AWS production."
            ),
        },
    ]

    for doc in sample_docs:
        ingest_resp = client.post("/v1/ingest", headers=headers, json=doc)
        print("Ingested:", json.dumps(ingest_resp.json(), indent=2))

    # 2. Run the LangGraph Reference AI Agent
    agent = build_reference_agent(http_client=client, telemetry=app.state.telemetry)
    result = agent.invoke({"query": "How does the Context Gateway handle provenance and authentication?"})

    print("\n--- Reference AI Agent Response ---")
    print("Answer:", result["final_answer"])
    print("Groundedness Score:", result["groundedness_score"])
    print("Guardrail Passed:", result["guardrail_passed"])
    print("Citations:", json.dumps(result["citations"], indent=2))

    # 3. Inspect Observability Metrics
    metrics = client.get("/v1/metrics", headers=headers).json()
    print("\n--- Telemetry & Cost Metrics ---")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
