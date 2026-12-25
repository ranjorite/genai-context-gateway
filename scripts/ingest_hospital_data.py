"""Ingest the cloned Real Python hospital dataset (SQL + Hybrid RAG) and query via LangGraph."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from genai_platform.agents.reference_agent import build_reference_agent
from genai_platform.gateway.app import create_app
from genai_platform.rag.hospital_loader import load_hospital_dataset


def main() -> None:
    dataset_dir = Path(__file__).resolve().parents[2] / "realpython_materials" / "langchain-rag-app" / "data"
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Cloned dataset not found at {dataset_dir}")

    app = create_app()
    rag_counts = load_hospital_dataset(
        data_dir=dataset_dir,
        store=app.state.store,
        llm=app.state.llm,
        max_physicians=50,
        max_reviews=100,
        enrich=True,
    )
    sql_counts = app.state.sql_store.load_from_csv_dir(dataset_dir, max_visits=2000)
    print("Ingested RAG:", json.dumps(rag_counts, indent=2))
    print("Ingested SQL:", json.dumps(sql_counts, indent=2))

    client = TestClient(app)
    agent = build_reference_agent(http_client=client, telemetry=app.state.telemetry)

    queries = [
        "What is the average billing amount by payer?",
        "What do patient reviews say about Wallace-Hamilton hospital and Laura Brown?",
        "How many hospitals are in each state and what do patient reviews say about communication?",
    ]
    for q in queries:
        res = agent.invoke({"query": q})
        print(f"\n=== Query: {q} ===")
        print("Intent:", res["intent"], "| Retries:", res["retry_count"])
        print("Answer:", res["final_answer"])
        print("Groundedness:", res["groundedness_score"], "| Passed:", res["guardrail_passed"])
        print("Citations:", json.dumps(res["citations"][:2], indent=2))


if __name__ == "__main__":
    main()
