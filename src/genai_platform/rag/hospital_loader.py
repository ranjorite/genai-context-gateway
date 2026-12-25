"""Loader for the cloned Real Python hospital dataset (structured CSVs + unstructured reviews)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from genai_platform.agents.enrichment import SemanticEnrichmentAgent
from genai_platform.llm.gateway import LLMProvider
from genai_platform.rag.store import HybridContextStore


def load_hospital_dataset(
    data_dir: Path,
    store: HybridContextStore,
    llm: LLMProvider | None = None,
    max_physicians: int = 50,
    max_reviews: int = 100,
    enrich: bool = False,
) -> dict[str, int]:
    """Ingest hospitals, payers, physicians, and patient reviews with lineage & graph links."""
    counts = {"hospitals": 0, "payers": 0, "physicians": 0, "reviews": 0, "chunks_total": 0}
    enricher = SemanticEnrichmentAgent(llm) if (enrich and llm is not None) else None

    def _ingest_row(doc_id: str, source: str, section: str, text: str, links: dict[str, float]) -> None:
        chunks = store.ingest_document(
            doc_id=doc_id, source=source, content=text, section=section, rebuild=False
        )
        for chunk in chunks:
            enrichment: dict[str, Any] = {"relationship_scores": links, "synonyms": [section]}
            if enricher:
                llm_enrich, _ = enricher.enrich_chunk(chunk.text, doc_id)
                enrichment["business_description"] = llm_enrich.get("business_description", "")
                enrichment["synonyms"] = llm_enrich.get("synonyms", [section])
                enrichment["relationship_scores"].update(llm_enrich.get("relationship_scores", {}))
            store.attach_enrichment(chunk.provenance.chunk_id, enrichment, save=False)
        counts["chunks_total"] += len(chunks)

    hospitals_path = data_dir / "hospitals.csv"
    if hospitals_path.exists():
        with hospitals_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                doc_id = f"hospital-{row['hospital_id']}"
                text = f"Hospital {row['hospital_name']} (ID {row['hospital_id']}) operates in state {row['hospital_state']}."
                _ingest_row(
                    doc_id,
                    f"csv://hospitals.csv#id={row['hospital_id']}",
                    "hospital",
                    text,
                    {f"state:{row['hospital_state']}": 0.95},
                )
                counts["hospitals"] += 1

    payers_path = data_dir / "payers.csv"
    if payers_path.exists():
        with payers_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                doc_id = f"payer-{row['payer_id']}"
                text = f"Insurance payer {row['payer_name']} (ID {row['payer_id']}) is an accepted healthcare payer."
                _ingest_row(
                    doc_id,
                    f"csv://payers.csv#id={row['payer_id']}",
                    "payer",
                    text,
                    {"healthcare_billing": 0.9},
                )
                counts["payers"] += 1

    physicians_path = data_dir / "physicians.csv"
    if physicians_path.exists():
        with physicians_path.open("r", encoding="utf-8-sig") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if idx >= max_physicians:
                    break
                doc_id = f"physician-{row['physician_id']}"
                text = (
                    f"Physician {row['physician_name']} (ID {row['physician_id']}) graduated from "
                    f"{row['medical_school']} in {row['physician_grad_year'][:4]}."
                )
                _ingest_row(
                    doc_id,
                    f"csv://physicians.csv#id={row['physician_id']}",
                    "physician",
                    text,
                    {row["medical_school"]: 0.85},
                )
                counts["physicians"] += 1

    reviews_path = data_dir / "reviews.csv"
    if reviews_path.exists():
        with reviews_path.open("r", encoding="utf-8-sig") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if idx >= max_reviews:
                    break
                doc_id = f"review-{row['review_id']}"
                text = (
                    f"Patient review for hospital {row['hospital_name']} and physician "
                    f"{row['physician_name']} (visit {row['visit_id']}): {row['review']}"
                )
                _ingest_row(
                    doc_id,
                    f"csv://reviews.csv#id={row['review_id']}",
                    "patient_review",
                    text,
                    {row["hospital_name"]: 0.95, row["physician_name"]: 0.9},
                )
                counts["reviews"] += 1

    store._rebuild_indices()
    store.save()
    return counts
