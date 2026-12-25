"""Golden-dataset LLM & RAG evaluation harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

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
        intent_ok = data.get("intent") == case["expected_intent"]
        ground_ok = (data.get("groundedness_score") or 0.0) >= case["min_groundedness"]
        ok = resp.status_code == 200 and intent_ok and ground_ok and data.get("guardrail_passed") is True
        grounded_scores.append(data.get("groundedness_score") or 0.0)
        results.append(
            {
                "id": case["id"],
                "passed": ok,
                "intent": data.get("intent"),
                "groundedness": data.get("groundedness_score"),
            }
        )
        if ok:
            passed += 1

    summary = {
        "total_cases": len(cases),
        "passed_cases": passed,
        "pass_rate": round(passed / max(1, len(cases)), 3),
        "avg_groundedness": round(sum(grounded_scores) / max(1, len(grounded_scores)), 3),
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
