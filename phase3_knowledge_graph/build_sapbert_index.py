"""
build_sapbert_index.py — Build a SapBERT FAISS index from the Knowledge Graph
-------------------------------------------------------------------------------
Reads all 76 concept nodes from the knowledge graph and encodes them using
SapBERT to create a FAISS nearest-neighbour index for entity linking.

Usage:
    python phase3_knowledge_graph/build_sapbert_index.py

Output:
    phase3_knowledge_graph/sapbert_faiss_index/
        umls.faiss      — FAISS flat inner-product index
        metadata.json   — Parallel CUI + name lists
"""

import os
import sys
import pickle
from pathlib import Path

# Add parent to path so we can import sibling modules
sys.path.insert(0, str(Path(__file__).parent))

from entity_linker import EntityLinker

GRAPH_PATH = Path(__file__).parent / "knowledge_graph.gpickle"
INDEX_DIR  = Path(__file__).parent / "sapbert_faiss_index"


def main():
    # 1. Load the knowledge graph
    if not GRAPH_PATH.exists():
        print(f"Error: Graph not found at {GRAPH_PATH}")
        print("Run: python phase3_knowledge_graph/build_graph.py --mock")
        sys.exit(1)

    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)

    print(f"✓ Loaded knowledge graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # 2. Extract all CUIs and canonical names from the graph
    cui_list = []
    name_list = []
    for node_id, data in G.nodes(data=True):
        cui_list.append(node_id)
        name_list.append(data.get("name", node_id))

    print(f"✓ Found {len(cui_list)} concepts to index")
    print(f"  Sample: {list(zip(cui_list[:5], name_list[:5]))}")

    # 3. Build the SapBERT FAISS index
    print(f"\nBuilding SapBERT index (this downloads the model on first run ~400MB)...")
    linker = EntityLinker()
    linker.build_index(cui_list, name_list, save_dir=INDEX_DIR)

    # 4. Smoke test
    print("\n── Smoke Test ──────────────────────────────────────")
    test_queries = [
        "bad headache",
        "high temperature",
        "pain reliever tablet",
        "chest pain",
        "sugar disease",
        "trouble breathing",
    ]

    linker2 = EntityLinker()
    linker2.load_index(INDEX_DIR)

    for query in test_queries:
        results = linker2.link(query, top_k=3)
        top = results[0]
        print(f"  '{query}' → {top['name']} ({top['cui']})  score={top['score']:.4f}")

    print(f"\n✓ SapBERT FAISS index saved to: {INDEX_DIR}")
    print(f"  Files: umls.faiss + metadata.json")
    print(f"  Total concepts indexed: {len(cui_list)}")


if __name__ == "__main__":
    main()
