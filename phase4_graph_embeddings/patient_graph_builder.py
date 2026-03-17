"""
Phase 4 — Step 3: Patient Subgraph Builder
-------------------------------------------
Real-time inference module.  Given a raw patient query, it:
  1. Calls the Phase 3 entity linker to resolve text → UMLS CUIs
  2. Fetches 1-hop graph context from Phase 3 knowledge graph
  3. Queries the Phase 4 FAISS index for top-k semantically similar CUIs
  4. Returns a ranked subgraph JSON — the direct input for Phase 5's Ollama CoT prompt

Usage:
  python phase4_graph_embeddings/patient_graph_builder.py \
      --text "I have a headache and fever, and I take ibuprofen"
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import networkx as nx

GRAPH_PATH = "spark_chatbot/phase3_knowledge_graph/knowledge_graph.gpickle"
EMB_PATH   = "spark_chatbot/phase4_graph_embeddings/node_embeddings.pkl"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_graph(path: str):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    else:
        # Inline mock matching Phase3 spec
        import networkx as nx
        G = nx.DiGraph()
        G.add_node("C0018681", name="Headache",        type_l1="Symptom",    type_l2="Primary Symptom",  tui="T184")
        G.add_node("C0015967", name="Fever",           type_l1="Symptom",    type_l2="Associated Pain",  tui="T184")
        G.add_node("C0042769", name="Viral infection", type_l1="Disease",    type_l2="Active Condition", tui="T047")
        G.add_node("C0020740", name="Ibuprofen",       type_l1="Medication", type_l2="OTC",              tui="T121")
        G.add_node("C0018193", name="Migraine",        type_l1="Disease",    type_l2="Active Condition", tui="T047")
        G.add_node("C0027497", name="Nausea",          type_l1="Symptom",    type_l2="Associated Pain",  tui="T184")
        G.add_node("C0011849", name="Diabetes",        type_l1="Disease",    type_l2="Active Condition", tui="T047")
        G.add_node("C0025517", name="Metformin",       type_l1="Medication", type_l2="Prescription Drug",tui="T121")
        G.add_edge("C0018681", "C0018193", rel="manifestation_of")
        G.add_edge("C0015967", "C0042769", rel="manifestation_of")
        G.add_edge("C0020740", "C0018681", rel="treats")
        G.add_edge("C0020740", "C0015967", rel="treats")
        G.add_edge("C0042769", "C0018681", rel="causes")
        G.add_edge("C0025517", "C0011849", rel="treats")
        return G


def load_embeddings(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def mock_entity_link(text: str) -> list[dict]:
    """
    Simulates the Phase 3 SapBERT entity linker.
    Replace with: from phase3_knowledge_graph.entity_linker import EntityLinker
    """
    keyword_map = {
        "headache":        ("C0018681", "Headache",        "Symptom"),
        "fever":           ("C0015967", "Fever",           "Symptom"),
        "viral infection": ("C0042769", "Viral infection", "Disease"),
        "ibuprofen":       ("C0020740", "Ibuprofen",       "Medication"),
        "migraine":        ("C0018193", "Migraine",        "Disease"),
        "nausea":          ("C0027497", "Nausea",          "Symptom"),
        "diabetes":        ("C0011849", "Diabetes",        "Disease"),
        "metformin":       ("C0025517", "Metformin",       "Medication"),
    }
    found = []
    lower_text = text.lower()
    for kw, (cui, name, label) in keyword_map.items():
        if kw in lower_text:
            found.append({"text": kw, "cui": cui, "name": name, "label": label, "link_score": 1.0})
    return found


def get_graph_context(G: nx.DiGraph, cui: str) -> dict:
    """Return 1-hop outgoing and incoming edges for a CUI node."""
    if cui not in G:
        return {"in_graph": False, "outgoing": [], "incoming": []}
    outgoing = [
        {"rel": data["rel"], "target_cui": tgt, "target_name": G.nodes[tgt].get("name", tgt),
         "target_type": G.nodes[tgt].get("type_l1", "Unknown")}
        for _, tgt, data in G.out_edges(cui, data=True)
    ]
    incoming = [
        {"rel": data["rel"], "source_cui": src, "source_name": G.nodes[src].get("name", src),
         "source_type": G.nodes[src].get("type_l1", "Unknown")}
        for src, _, data in G.in_edges(cui, data=True)
    ]
    return {"in_graph": True, "outgoing": outgoing, "incoming": incoming}


def faiss_similar(embeddings: dict, query_cui: str, top_k: int = 5) -> list[dict]:
    """
    Cosine similarity search over in-memory embeddings.
    Uses sklearn (no compilation needed) — identical results to FAISS IndexFlatIP.
    In production on Colab: swap to EmbeddingIndex.load() from lsh_index.py for GPU speed.
    """
    if not embeddings or query_cui not in embeddings:
        return []

    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    cuis   = list(embeddings.keys())
    matrix = np.stack([embeddings[c] for c in cuis], axis=0).astype("float32")
    query  = embeddings[query_cui].reshape(1, -1)
    sims   = cos_sim(query, matrix)[0]
    ranked = sorted(enumerate(sims), key=lambda x: -x[1])

    query_idx = cuis.index(query_cui)
    results = []
    for idx, score in ranked:
        if idx == query_idx:
            continue
        results.append({"cui": cuis[idx], "score": float(round(score, 4))})
        if len(results) == top_k:
            break
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Main builder
# ──────────────────────────────────────────────────────────────────────────────

def build_patient_subgraph(raw_text: str) -> dict:
    """
    Entry point for Phase 5's Ollama CoT prompt builder.
    Returns a structured dict containing enriched patient context.
    """
    G          = load_graph(GRAPH_PATH)
    embeddings = load_embeddings(EMB_PATH)

    # Step 1: Link text entities to UMLS CUIs
    entities = mock_entity_link(raw_text)
    if not entities:
        return {"input_text": raw_text, "entities": [], "error": "No entities recognised"}

    patient_cuis = [e["cui"] for e in entities]

    # Step 2 + 3: Enrich each entity with graph context + embedding similar concepts
    subgraph_context = []
    for entity in entities:
        cui  = entity["cui"]
        gc   = get_graph_context(G, cui)
        sim  = faiss_similar(embeddings, cui, top_k=5)

        # Annotate similar concepts with name + type from graph if available
        for s in sim:
            node_data = G.nodes.get(s["cui"], {})
            s["name"] = node_data.get("name", s["cui"])
            s["type"] = node_data.get("type_l1", "Unknown")

        subgraph_context.append({
            "text":             entity["text"],
            "cui":              cui,
            "name":             entity["name"],
            "type":             entity["label"],
            "link_score":       entity["link_score"],
            "direct_relations": gc,
            "similar_concepts": sim,
        })

    return {
        "input_text":        raw_text,
        "patient_cui_nodes": patient_cuis,
        "subgraph_context":  subgraph_context,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patient Subgraph Builder")
    parser.add_argument("--text", type=str,
                        default="I have a severe headache and a fever. I took ibuprofen.",
                        help="Raw patient query text")
    args = parser.parse_args()

    result = build_patient_subgraph(args.text)

    print("\n" + "=" * 60)
    print("PATIENT SUBGRAPH CONTEXT (Phase 5 Ollama input)")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print("\n✓ Patient subgraph built successfully.")
    print("  → Pass 'subgraph_context' dict to Phase 5 Ollama CoT prompts.")
