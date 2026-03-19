"""
Phase 4 — Patient Database (SQLite)
-------------------------------------
Persistent per-patient subgraph storage.

Tables:
  patients      — registry of patient sessions
  patient_nodes — CUI nodes in each patient's subgraph with relevance scores
  patient_edges — relationships between nodes in the patient's subgraph

Usage:
    from spark_chatbot.phase4_graph_embeddings.patient_db import PatientDB
    db = PatientDB()
    db.get_or_create_patient("patient-001")
    db.merge_subgraph("patient-001", nodes=[...], edges=[...])
    G = db.load_subgraph("patient-001")  # → NetworkX DiGraph
"""

import os
import sqlite3
import json
from datetime import datetime
from typing import Optional

import networkx as nx

# Default DB location — alongside the Phase 4 outputs
_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "patient_data.db"
)


class PatientDB:
    """SQLite-backed storage for per-patient subgraphs."""

    def __init__(self, db_path: str = _DEFAULT_DB_PATH):
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id   TEXT PRIMARY KEY,
                    created_at   TEXT DEFAULT (datetime('now')),
                    last_query   TEXT
                );

                CREATE TABLE IF NOT EXISTS patient_nodes (
                    patient_id   TEXT NOT NULL,
                    cui          TEXT NOT NULL,
                    name         TEXT,
                    type_l1      TEXT,
                    type_l2      TEXT,
                    source       TEXT,
                    relevance    REAL DEFAULT 0.0,
                    added_at     TEXT DEFAULT (datetime('now')),
                    PRIMARY KEY (patient_id, cui),
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
                );

                CREATE TABLE IF NOT EXISTS patient_edges (
                    patient_id   TEXT NOT NULL,
                    source_cui   TEXT NOT NULL,
                    target_cui   TEXT NOT NULL,
                    rel          TEXT NOT NULL,
                    added_at     TEXT DEFAULT (datetime('now')),
                    PRIMARY KEY (patient_id, source_cui, target_cui, rel),
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
                );
            """)

    # ── Patient management ────────────────────────────────────────────────

    def get_or_create_patient(self, patient_id: str) -> dict:
        """Ensure a patient row exists. Returns patient info dict."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
            if row:
                return dict(row)
            conn.execute(
                "INSERT INTO patients (patient_id) VALUES (?)", (patient_id,)
            )
            return {"patient_id": patient_id, "created_at": datetime.utcnow().isoformat(), "last_query": None}

    def update_last_query(self, patient_id: str):
        """Update the last_query timestamp for a patient."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE patients SET last_query = datetime('now') WHERE patient_id = ?",
                (patient_id,)
            )

    # ── Subgraph merge ────────────────────────────────────────────────────

    def merge_subgraph(self, patient_id: str, nodes: list[dict], edges: list[dict]):
        """
        Merge new nodes and edges into an existing patient subgraph.

        Uses a single connection for all operations to avoid locking issues.
        If a node already exists, relevance is updated to max(old, new).
        """
        with self._connect() as conn:
            # Ensure patient exists (inline to avoid separate connection)
            conn.execute(
                "INSERT OR IGNORE INTO patients (patient_id) VALUES (?)",
                (patient_id,)
            )

            for node in nodes:
                existing = conn.execute(
                    "SELECT relevance FROM patient_nodes WHERE patient_id = ? AND cui = ?",
                    (patient_id, node["cui"])
                ).fetchone()

                new_relevance = node.get("relevance", 0.0)
                if existing:
                    new_relevance = max(existing["relevance"], new_relevance)

                conn.execute("""
                    INSERT OR REPLACE INTO patient_nodes
                        (patient_id, cui, name, type_l1, type_l2, source, relevance)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    patient_id,
                    node["cui"],
                    node.get("name", node["cui"]),
                    node.get("type_l1", "Unknown"),
                    node.get("type_l2", "Unknown"),
                    node.get("source", "unknown"),
                    new_relevance,
                ))

            for edge in edges:
                conn.execute("""
                    INSERT OR IGNORE INTO patient_edges
                        (patient_id, source_cui, target_cui, rel)
                    VALUES (?, ?, ?, ?)
                """, (
                    patient_id,
                    edge["source_cui"],
                    edge["target_cui"],
                    edge["rel"],
                ))

            conn.execute(
                "UPDATE patients SET last_query = datetime('now') WHERE patient_id = ?",
                (patient_id,)
            )

    # ── Subgraph retrieval ────────────────────────────────────────────────

    def load_subgraph(self, patient_id: str) -> nx.DiGraph:
        """Load the full accumulated patient subgraph as a NetworkX DiGraph."""
        G = nx.DiGraph()

        with self._connect() as conn:
            nodes = conn.execute(
                "SELECT * FROM patient_nodes WHERE patient_id = ?", (patient_id,)
            ).fetchall()
            edges = conn.execute(
                "SELECT * FROM patient_edges WHERE patient_id = ?", (patient_id,)
            ).fetchall()

        for n in nodes:
            G.add_node(n["cui"],
                       name=n["name"],
                       type_l1=n["type_l1"],
                       type_l2=n["type_l2"],
                       source=n["source"],
                       relevance=n["relevance"])

        for e in edges:
            # Only add edge if both nodes exist
            if e["source_cui"] in G and e["target_cui"] in G:
                G.add_edge(e["source_cui"], e["target_cui"], rel=e["rel"])

        return G

    def get_subgraph_json(self, patient_id: str) -> dict:
        """
        Return the patient subgraph as a JSON-serialisable dict
        for use as LLM context.
        """
        G = self.load_subgraph(patient_id)

        nodes_out = []
        for cui, data in G.nodes(data=True):
            node_info = {
                "cui": cui,
                "name": data.get("name", cui),
                "type": data.get("type_l1", "Unknown"),
                "type_l2": data.get("type_l2", ""),
                "source": data.get("source", "unknown"),
                "relevance": data.get("relevance", 0.0),
                "outgoing": [],
                "incoming": [],
            }
            for _, tgt, edata in G.out_edges(cui, data=True):
                tgt_data = G.nodes[tgt]
                node_info["outgoing"].append({
                    "rel": edata.get("rel", ""),
                    "target_cui": tgt,
                    "target_name": tgt_data.get("name", tgt),
                    "target_type": tgt_data.get("type_l1", "Unknown"),
                })
            for src, _, edata in G.in_edges(cui, data=True):
                src_data = G.nodes[src]
                node_info["incoming"].append({
                    "rel": edata.get("rel", ""),
                    "source_cui": src,
                    "source_name": src_data.get("name", src),
                    "source_type": src_data.get("type_l1", "Unknown"),
                })
            nodes_out.append(node_info)

        # Sort by relevance descending so the LLM sees the most relevant first
        nodes_out.sort(key=lambda x: x["relevance"], reverse=True)

        return {
            "patient_id": patient_id,
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "subgraph_context": nodes_out,
        }

    def get_node_count(self, patient_id: str) -> int:
        """Return the number of nodes in a patient's subgraph."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM patient_nodes WHERE patient_id = ?",
                (patient_id,)
            ).fetchone()
            return row["cnt"] if row else 0


# ── CLI smoke test ────────────────────────────────────────────────────────

if __name__ == "__main__":
    db = PatientDB()

    test_id = "test-patient-001"
    print(f"Creating patient: {test_id}")
    db.get_or_create_patient(test_id)

    print("Merging nodes and edges...")
    db.merge_subgraph(test_id,
        nodes=[
            {"cui": "C0018681", "name": "Headache", "type_l1": "Symptom", "type_l2": "Primary Symptom", "source": "direct", "relevance": 0.97},
            {"cui": "C0018193", "name": "Migraine", "type_l1": "Disease", "type_l2": "Active Condition", "source": "neighbour", "relevance": 0.78},
        ],
        edges=[
            {"source_cui": "C0018681", "target_cui": "C0018193", "rel": "manifestation_of"},
        ],
    )

    G = db.load_subgraph(test_id)
    print(f"Loaded subgraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    ctx = db.get_subgraph_json(test_id)
    print(json.dumps(ctx, indent=2))
    print("\n✓ PatientDB smoke test passed.")
