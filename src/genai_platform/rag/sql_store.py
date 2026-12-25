"""Read-only SQLite structured context store with ABAC state filtering and lineage."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


@dataclass
class SQLQueryResult:
    """Structured query result with lineage, provenance, and applied policy."""

    rows: list[dict[str, Any]]
    row_count: int
    sql_executed: str
    source_tables: list[str]
    result_hash: str
    policy_applied: str


class StructuredSQLStore:
    """SQLite store for structured healthcare tables with read-only & ABAC guardrails."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS hospitals (
                hospital_id INTEGER PRIMARY KEY,
                hospital_name TEXT NOT NULL,
                hospital_state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS payers (
                payer_id INTEGER PRIMARY KEY,
                payer_name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS physicians (
                physician_id INTEGER PRIMARY KEY,
                physician_name TEXT NOT NULL,
                medical_school TEXT,
                grad_year TEXT,
                salary REAL
            );
            CREATE TABLE IF NOT EXISTS visits (
                visit_id INTEGER PRIMARY KEY,
                patient_id INTEGER,
                hospital_id INTEGER,
                physician_id INTEGER,
                payer_id INTEGER,
                admission_type TEXT,
                billing_amount REAL,
                visit_status TEXT,
                date_of_admission TEXT,
                discharge_date TEXT
            );
            """
        )
        self.conn.commit()

    def load_from_csv_dir(self, data_dir: Path, max_visits: int = 2000) -> dict[str, int]:
        """Load structured CSVs into SQLite idempotently."""
        counts = {"hospitals": 0, "payers": 0, "physicians": 0, "visits": 0}
        cur = self.conn.cursor()

        hospitals_csv = data_dir / "hospitals.csv"
        if hospitals_csv.exists():
            with hospitals_csv.open("r", encoding="utf-8-sig") as f:
                rows = [
                    (int(r["hospital_id"]), r["hospital_name"], r["hospital_state"])
                    for r in csv.DictReader(f)
                ]
            cur.executemany(
                "INSERT OR REPLACE INTO hospitals (hospital_id, hospital_name, hospital_state) VALUES (?, ?, ?)",
                rows,
            )
            counts["hospitals"] = len(rows)

        payers_csv = data_dir / "payers.csv"
        if payers_csv.exists():
            with payers_csv.open("r", encoding="utf-8-sig") as f:
                rows = [(int(r["payer_id"]), r["payer_name"]) for r in csv.DictReader(f)]
            cur.executemany(
                "INSERT OR REPLACE INTO payers (payer_id, payer_name) VALUES (?, ?)",
                rows,
            )
            counts["payers"] = len(rows)

        physicians_csv = data_dir / "physicians.csv"
        if physicians_csv.exists():
            with physicians_csv.open("r", encoding="utf-8-sig") as f:
                rows = [
                    (
                        int(r["physician_id"]),
                        r["physician_name"],
                        r.get("medical_school", ""),
                        r.get("physician_grad_year", "")[:4],
                        float(r["salary"]) if r.get("salary") else 0.0,
                    )
                    for r in csv.DictReader(f)
                ]
            cur.executemany(
                "INSERT OR REPLACE INTO physicians (physician_id, physician_name, medical_school, grad_year, salary) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            counts["physicians"] = len(rows)

        visits_csv = data_dir / "visits.csv"
        if visits_csv.exists():
            with visits_csv.open("r", encoding="utf-8-sig") as f:
                rows = []
                for idx, r in enumerate(csv.DictReader(f)):
                    if idx >= max_visits:
                        break
                    rows.append(
                        (
                            int(r["visit_id"]),
                            int(r["patient_id"]),
                            int(r["hospital_id"]),
                            int(r["physician_id"]),
                            int(r["payer_id"]),
                            r.get("admission_type", ""),
                            float(r["billing_amount"]) if r.get("billing_amount") else 0.0,
                            r.get("visit_status", ""),
                            r.get("date_of_admission", ""),
                            r.get("discharge_date", ""),
                        )
                    )
            cur.executemany(
                """
                INSERT OR REPLACE INTO visits (
                    visit_id, patient_id, hospital_id, physician_id, payer_id,
                    admission_type, billing_amount, visit_status, date_of_admission, discharge_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            counts["visits"] = len(rows)

        self.conn.commit()
        return counts

    @staticmethod
    def validate_readonly_sql(sql: str) -> str:
        """Ensure SQL is a single read-only SELECT statement."""
        cleaned = sql.strip().rstrip(";")
        if ";" in cleaned:
            raise ValueError("Multiple SQL statements are not permitted.")
        if not re.match(r"^\s*(SELECT|WITH)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only SELECT or WITH read-only queries are permitted.")
        if FORBIDDEN_SQL_KEYWORDS.search(cleaned):
            raise ValueError("Forbidden SQL keyword detected; read-only queries only.")
        return cleaned

    def execute_scoped_query(
        self,
        sql: str,
        allowed_states: list[str] | None = None,
        limit: int = 25,
    ) -> SQLQueryResult:
        """Execute a validated read-only SQL query with ABAC state scoping."""
        cleaned = self.validate_readonly_sql(sql)
        states = allowed_states or ["*"]

        # Apply ABAC state filtering via CTE shadowing when caller is state-restricted
        if "*" not in states:
            safe_states = [re.sub(r"[^A-Za-z]", "", s).upper() for s in states if s.strip()]
            if not safe_states:
                raise ValueError("No valid authorized states in token claims.")
            in_clause = ", ".join(f"'{s}'" for s in safe_states)
            # Shadow hospitals and visits with state-scoped CTEs on a fresh temp view/subquery
            scoped_conn = sqlite3.connect(":memory:")
            scoped_conn.row_factory = sqlite3.Row
            self.conn.backup(scoped_conn)
            scoped_conn.execute(f"DELETE FROM visits WHERE hospital_id NOT IN (SELECT hospital_id FROM hospitals WHERE UPPER(hospital_state) IN ({in_clause}))")
            scoped_conn.execute(f"DELETE FROM hospitals WHERE UPPER(hospital_state) NOT IN ({in_clause})")
            cur = scoped_conn.execute(f"SELECT * FROM ({cleaned}) LIMIT ?", (limit,))
            rows = [dict(r) for r in cur.fetchall()]
            scoped_conn.close()
            policy_applied = f"ABAC_STATE_FILTER:{','.join(safe_states)}"
        else:
            cur = self.conn.execute(f"SELECT * FROM ({cleaned}) LIMIT ?", (limit,))
            rows = [dict(r) for r in cur.fetchall()]
            policy_applied = "ABAC_STATE_FILTER:ALL"

        referenced_tables = [
            tbl
            for tbl in ("hospitals", "payers", "physicians", "visits")
            if re.search(rf"\b{tbl}\b", cleaned, re.IGNORECASE)
        ]
        result_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        return SQLQueryResult(
            rows=rows,
            row_count=len(rows),
            sql_executed=cleaned,
            source_tables=referenced_tables or ["unknown"],
            result_hash=result_hash,
            policy_applied=policy_applied,
        )
