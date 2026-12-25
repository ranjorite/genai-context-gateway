"""Hybrid RAG store with chunk lineage, provenance, BM25 + dense RRF, and Knowledge Graph."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from genai_platform.rag.embeddings import EmbeddingProvider, get_embedding_provider


@dataclass
class Provenance:
    """Lineage and provenance metadata for every retrieved chunk."""

    doc_id: str
    source: str
    chunk_id: str
    chunk_index: int
    content_hash: str
    ingested_at: str
    section: str = "general"


@dataclass
class DocumentChunk:
    """Stored chunk with text, provenance, and optional semantic enrichment."""

    text: str
    provenance: Provenance
    enrichment: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    """Hybrid search result with evidence, score, provenance, and graph context."""

    chunk_id: str
    text: str
    score: float
    dense_score: float
    bm25_score: float
    provenance: Provenance
    enrichment: dict[str, Any]
    related_entities: list[dict[str, Any]]


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Split text into overlapping word-boundary chunks."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


class HybridContextStore:
    """In-memory + JSON-persisted hybrid vector/BM25 store with Knowledge Graph."""

    def __init__(
        self,
        storage_path: Path | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.storage_path = storage_path
        self.embedder = embedder or get_embedding_provider()
        self.chunks: list[DocumentChunk] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        # Knowledge graph: entity -> {synonyms: [...], relationships: {target: score}}
        self.knowledge_graph: dict[str, dict[str, Any]] = {}

        if self.storage_path and self.storage_path.exists():
            self.load()

    def _rebuild_indices(self) -> None:
        if not self.chunks:
            self.embeddings = None
            self.bm25 = None
            return
        texts = [c.text for c in self.chunks]
        self.embeddings = self.embedder.embed(texts)
        tokenized = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def ingest_document(
        self,
        doc_id: str,
        source: str,
        content: str,
        section: str = "general",
        chunk_size: int = 120,
        overlap: int = 20,
        rebuild: bool = True,
    ) -> list[DocumentChunk]:
        """Chunk, hash, and index a document with full lineage metadata."""
        pieces = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
        now = datetime.now(timezone.utc).isoformat()
        added: list[DocumentChunk] = []

        for idx, piece in enumerate(pieces):
            content_hash = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{doc_id}::c{idx}::{content_hash[:8]}"
            # Skip exact duplicate chunk_id
            if any(c.provenance.chunk_id == chunk_id for c in self.chunks):
                continue
            prov = Provenance(
                doc_id=doc_id,
                source=source,
                chunk_id=chunk_id,
                chunk_index=idx,
                content_hash=content_hash,
                ingested_at=now,
                section=section,
            )
            chunk = DocumentChunk(text=piece, provenance=prov)
            self.chunks.append(chunk)
            added.append(chunk)

        if rebuild:
            self._rebuild_indices()
            self.save()
        return added

    def attach_enrichment(self, chunk_id: str, enrichment: dict[str, Any], save: bool = True) -> bool:
        """Attach semantic enrichment metadata and update the Knowledge Graph."""
        for chunk in self.chunks:
            if chunk.provenance.chunk_id == chunk_id:
                chunk.enrichment = enrichment
                entity_key = chunk.provenance.doc_id
                node = self.knowledge_graph.setdefault(
                    entity_key, {"synonyms": [], "relationships": {}}
                )
                for syn in enrichment.get("synonyms", []):
                    if syn not in node["synonyms"]:
                        node["synonyms"].append(syn)
                for target, score in enrichment.get("relationship_scores", {}).items():
                    node["relationships"][target] = score
                if save:
                    self.save()
                return True
        return False

    def hybrid_search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        """Combine dense cosine similarity and BM25 using Reciprocal Rank Fusion (RRF)."""
        if not self.chunks or self.embeddings is None or self.bm25 is None:
            return []

        q_vec = self.embedder.embed([query])[0]
        dense_scores = self.embeddings @ q_vec
        bm25_scores = np.array(self.bm25.get_scores(query.lower().split()), dtype=np.float32)

        dense_ranks = np.argsort(-dense_scores)
        bm25_ranks = np.argsort(-bm25_scores)

        rrf_k = 60.0
        rrf_scores = np.zeros(len(self.chunks), dtype=np.float32)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

        top_indices = np.argsort(-rrf_scores)[:top_k]
        hits: list[SearchHit] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            kg_node = self.knowledge_graph.get(chunk.provenance.doc_id, {})
            related = [
                {"entity": k, "score": v}
                for k, v in kg_node.get("relationships", {}).items()
            ]
            hits.append(
                SearchHit(
                    chunk_id=chunk.provenance.chunk_id,
                    text=chunk.text,
                    score=round(float(rrf_scores[int(idx)]), 5),
                    dense_score=round(float(dense_scores[int(idx)]), 4),
                    bm25_score=round(float(bm25_scores[int(idx)]), 4),
                    provenance=chunk.provenance,
                    enrichment=chunk.enrichment,
                    related_entities=related,
                )
            )
        return hits

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [
                {
                    "text": c.text,
                    "provenance": asdict(c.provenance),
                    "enrichment": c.enrichment,
                }
                for c in self.chunks
            ],
            "knowledge_graph": self.knowledge_graph,
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        payload = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.chunks = [
            DocumentChunk(
                text=item["text"],
                provenance=Provenance(**item["provenance"]),
                enrichment=item.get("enrichment", {}),
            )
            for item in payload.get("chunks", [])
        ]
        self.knowledge_graph = payload.get("knowledge_graph", {})
        self._rebuild_indices()
