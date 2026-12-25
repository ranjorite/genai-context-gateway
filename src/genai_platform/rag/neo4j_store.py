"""Optional Neo4j Cypher Knowledge Graph adapter with read-only validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any


FORBIDDEN_CYPHER_KEYWORDS = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|CALL\s+dbms)\b",
    re.IGNORECASE,
)


@dataclass
class CypherQueryResult:
    """Result from Neo4j Cypher execution with provenance."""

    rows: list[dict[str, Any]]
    row_count: int
    cypher_executed: str
    result_hash: str


class Neo4jGraphStore:
    """Read-only Neo4j Cypher adapter for Knowledge-Graph-backed RAG."""

    def __init__(self, uri: str, username: str, password: str) -> None:
        self.uri = uri
        self.username = username
        self.password = password

    @staticmethod
    def validate_readonly_cypher(cypher: str) -> str:
        """Ensure Cypher query is read-only (no CREATE/MERGE/DELETE/SET/DROP)."""
        cleaned = cypher.strip().rstrip(";")
        if ";" in cleaned:
            raise ValueError("Multiple Cypher statements are not permitted.")
        if FORBIDDEN_CYPHER_KEYWORDS.search(cleaned):
            raise ValueError("Forbidden Cypher write keyword detected; read-only queries only.")
        if not re.match(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|RETURN)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only read-only MATCH/RETURN Cypher queries are permitted.")
        return cleaned

    def execute_readonly(self, cypher: str, limit: int = 25) -> CypherQueryResult:
        """Execute a validated read-only Cypher query against Neo4j."""
        from neo4j import GraphDatabase  # Optional dependency when Neo4j is enabled

        cleaned = self.validate_readonly_cypher(cypher)
        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        try:
            with driver.session(database="neo4j") as session:
                records = session.run(cleaned).data()[:limit]
        finally:
            driver.close()

        result_hash = hashlib.sha256(
            json.dumps(records, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        return CypherQueryResult(
            rows=records,
            row_count=len(records),
            cypher_executed=cleaned,
            result_hash=result_hash,
        )
