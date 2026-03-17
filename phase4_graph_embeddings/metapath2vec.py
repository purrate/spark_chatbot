"""
Phase 4 — Step 1: Node2Vec Graph Embedding Generation
------------------------------------------------------
Loads the Phase 3 knowledge graph (knowledge_graph.gpickle) and generates
128-dimensional Node2Vec embeddings for each UMLS CUI node.

Output: phase4_graph_embeddings/node_embeddings.pkl
        {cui_string: np.array(128,)}
"""

import os
import pickle
import json
import numpy as np
import networkx as nx
from node2vec import Node2Vec

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
GRAPH_PATH   = "phase3_knowledge_graph/knowledge_graph.gpickle"
OUTPUT_DIR   = "phase4_graph_embeddings"
OUTPUT_EMB   = os.path.join(OUTPUT_DIR, "node_embeddings.pkl")
OUTPUT_MAP   = os.path.join(OUTPUT_DIR, "index_cui_map.json")

# ──────────────────────────────────────────────────────────────
# Node2Vec hyper-parameters (from implementation plan)
# ──────────────────────────────────────────────────────────────
EMBEDDING_DIM  = 128
WALK_LENGTH    = 80
NUM_WALKS      = 10
P              = 1       # return parameter
Q              = 0.5     # in-out parameter (DFS-biased → structural)
WORKERS        = 4
WINDOW         = 5
EPOCHS         = 5

def mock_graph():
    """Create a small mock graph matching Phase 3 schema when .gpickle is absent."""
    G = nx.DiGraph()
    nodes = [
        ("C0018681", {"name": "Headache",           "type_l1": "Symptom",    "type_l2": "Primary Symptom",  "tui": "T184"}),
        ("C0015967", {"name": "Fever",              "type_l1": "Symptom",    "type_l2": "Associated Pain",  "tui": "T184"}),
        ("C0042769", {"name": "Viral infection",    "type_l1": "Disease",    "type_l2": "Active Condition", "tui": "T047"}),
        ("C0020740", {"name": "Ibuprofen",          "type_l1": "Medication", "type_l2": "OTC",              "tui": "T121"}),
        ("C0018193", {"name": "Migraine",           "type_l1": "Disease",    "type_l2": "Active Condition", "tui": "T047"}),
        ("C0027497", {"name": "Nausea",             "type_l1": "Symptom",    "type_l2": "Associated Pain",  "tui": "T184"}),
        ("C0011849", {"name": "Diabetes Mellitus",  "type_l1": "Disease",    "type_l2": "Active Condition", "tui": "T047"}),
        ("C0025517", {"name": "Metformin",          "type_l1": "Medication", "type_l2": "Prescription Drug","tui": "T121"}),
        ("C0013227", {"name": "Drug",               "type_l1": "Medication", "type_l2": "OTC",              "tui": "T121"}),
        ("C0018787", {"name": "Heart attack",       "type_l1": "Disease",    "type_l2": "Active Condition", "tui": "T047"}),
    ]
    G.add_nodes_from(nodes)
    edges = [
        ("C0018681", "C0018193", {"rel": "manifestation_of"}),
        ("C0015967", "C0042769", {"rel": "manifestation_of"}),
        ("C0020740", "C0018681", {"rel": "treats"}),
        ("C0020740", "C0015967", {"rel": "treats"}),
        ("C0042769", "C0018681", {"rel": "causes"}),
        ("C0025517", "C0011849", {"rel": "treats"}),
        ("C0018787", "C0018681", {"rel": "causes"}),
        ("C0027497", "C0018193", {"rel": "manifestation_of"}),
    ]
    G.add_edges_from(edges)
    return G


def load_graph(path: str) -> nx.DiGraph:
    if os.path.exists(path):
        print(f"Loading graph from {path}...")
        with open(path, "rb") as f:
            return pickle.load(f)
    else:
        print(f"[MOCK] {path} not found — using mock graph.")
        return mock_graph()


def generate_embeddings(G: nx.DiGraph) -> dict:
    """Run Node2Vec and return {cui: np.array(128,)} dict."""
    # node2vec requires an undirected graph for walks; we convert but keep CUI labels
    G_undirected = G.to_undirected()
    nodes = list(G_undirected.nodes())
    print(f"Graph: {len(nodes)} nodes, {G_undirected.number_of_edges()} edges")

    node2vec = Node2Vec(
        G_undirected,
        dimensions=EMBEDDING_DIM,
        walk_length=WALK_LENGTH,
        num_walks=NUM_WALKS,
        p=P,
        q=Q,
        workers=WORKERS,
        quiet=False,
    )

    print("Training Word2Vec on random walks...")
    model = node2vec.fit(window=WINDOW, min_count=1, batch_words=4, epochs=EPOCHS)

    embeddings = {}
    for cui in nodes:
        embeddings[cui] = np.array(model.wv[cui], dtype=np.float32)

    print(f"Generated {EMBEDDING_DIM}-dim embeddings for {len(embeddings)} nodes.")
    return embeddings


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    G = load_graph(GRAPH_PATH)
    embeddings = generate_embeddings(G)

    # Save embeddings dict
    with open(OUTPUT_EMB, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"✓ Saved embeddings → {OUTPUT_EMB}")

    # Save ordered CUI list (row order for FAISS index)
    cui_list = list(embeddings.keys())
    with open(OUTPUT_MAP, "w") as f:
        json.dump(cui_list, f, indent=2)
    print(f"✓ Saved CUI index map → {OUTPUT_MAP}")

    # Quick sanity print
    sample_cui = cui_list[0]
    print(f"\nSample: {sample_cui} → shape {embeddings[sample_cui].shape}, "
          f"first 5 values: {embeddings[sample_cui][:5]}")


if __name__ == "__main__":
    main()
