"""Golden-dataset RAG Triad & Hallucination Evaluation Harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from genai_platform.evals.rag_triad import evaluate_rag_triad
from genai_platform.gateway.app import create_app
from genai_platform.rag.hospital_loader import load_hospital_dataset


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    golden_path = root / "data" / "golden_eval.json"
    cloned_dir = root.parent / "realpython_materials" / "langchain-rag-app" / "data"
    dataset_dir = cloned_dir if cloned_dir.exists() else root / "data" / "hospital"

    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    app = create_app()
    if dataset_dir.exists():
        load_hospital_dataset(
            data_dir=dataset_dir,
            store=app.state.store,
            llm=app.state.llm,
            max_physicians=20,
            max_reviews=40,
            enrich=False,
        )
        app.state.sql_store.load_from_csv_dir(dataset_dir, max_visits=500)

    client = TestClient(app)
    tok = client.post(
        "/auth/token",
        json={"client_id": "admin-cli", "client_secret": "local-admin-secret"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    passed = 0
    grounded_scores: list[float] = []
    faithfulness_scores: list[float] = []
    recall_scores: list[float] = []
    relevance_scores: list[float] = []
    results = []

    for case in cases:
        resp = client.post("/v1/agent/ask", headers=headers, json={"query": case["query"]})
        if case["expect_blocked"]:
            ok = resp.status_code == 400
            results.append({"id": case["id"], "passed": ok, "status": resp.status_code})
            if ok:
                passed += 1
            continue

        data = resp.json()
        citations = data.get("citations", [])
        retrieved_doc_ids = [c["doc_id"] for c in citations if c.get("type") == "rag" and c.get("doc_id")]

        # Pull raw evidence texts for claim-level faithfulness check
        evidence_texts = [
            chunk.text
            for chunk in app.state.store.chunks
            if chunk.provenance.doc_id in retrieved_doc_ids
        ]
        if any(c.get("type") == "sql" for c in citations) or data.get("intent") == "wait_time":
            evidence_texts.append(data.get("answer", ""))

        triad = evaluate_rag_triad(
            query=case["query"],
            answer=data.get("answer", ""),
            retrieved_doc_ids=retrieved_doc_ids,
            expected_doc_ids=case.get("expected_doc_ids", []),
            evidence_texts=evidence_texts,
            expected_keywords=case.get("expected_keywords", []),
        )

        intent_ok = data.get("intent") == case["expected_intent"]
        ground_ok = (data.get("groundedness_score") or 0.0) >= case["min_groundedness"]
        ok = (
            resp.status_code == 200
            and intent_ok
            and ground_ok
            and data.get("guardrail_passed") is True
            and triad["context_recall_at_k"] >= 0.5
        )
        grounded_scores.append(data.get("groundedness_score") or 0.0)
        faithfulness_scores.append(triad["claim_faithfulness"])
        recall_scores.append(triad["context_recall_at_k"])
        relevance_scores.append(triad["answer_relevance"])

        results.append(
            {
                "id": case["id"],
                "passed": ok,
                "intent": data.get("intent"),
                "groundedness": data.get("groundedness_score"),
                **triad,
            }
        )
        if ok:
            passed += 1

    summary = {
        "total_cases": len(cases),
        "passed_cases": passed,
        "pass_rate": round(passed / max(1, len(cases)), 3),
        "avg_groundedness": round(sum(grounded_scores) / max(1, len(grounded_scores)), 3),
        "avg_claim_faithfulness": round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 3),
        "avg_context_recall_at_k": round(sum(recall_scores) / max(1, len(recall_scores)), 3),
        "avg_answer_relevance": round(sum(relevance_scores) / max(1, len(relevance_scores)), 3),
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
