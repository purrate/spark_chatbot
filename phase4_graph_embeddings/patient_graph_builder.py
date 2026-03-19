"""
Phase 4 — Patient Subgraph Builder
------------------------------------
Real-time inference module.  Given a raw patient query, it:
  1. Calls Phase 2 NER (mock fallback) to extract clinical entities
  2. Links entities to UMLS CUIs via MockEntityLinker (or real SapBERT)
  3. Fetches 1-hop graph context from Phase 3 knowledge graph
  4. Queries FAISS/sklearn index for top-k semantically similar CUIs
  5. Assigns relevance scores (direct / neighbour / similar)
  6. Persists the subgraph to SQLite via PatientDB
  7. Returns enriched subgraph JSON — the direct input for Phase 5 Ollama CoT

Usage:
  python -m spark_chatbot.phase4_graph_embeddings.patient_graph_builder \\
      --text "I have a headache and fever, and I take ibuprofen"
"""

import os
import sys
import json
import pickle
import argparse
import uuid
import numpy as np
import networkx as nx

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
GRAPH_PATH = os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph", "knowledge_graph.gpickle")
EMB_PATH   = os.path.join(os.path.dirname(__file__), "node_embeddings.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# Lazy singletons — avoid re-loading on every call
# ──────────────────────────────────────────────────────────────────────────────
_ner = None
_linker = None
_graph = None
_embeddings = None
_patient_db = None


def _get_ner():
    """Load Phase 2 NER model with automatic mock fallback."""
    global _ner
    if _ner is not None:
        return _ner

    # Try real Phase 2 NER first
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph"))
        from phase2_to_phase3 import Phase2NER

        # Check if real model weights exist
        model_path = os.path.join(os.path.dirname(__file__), "..", "phase2_ner_model", "biobert_hierarchical_ner")
        if os.path.isdir(model_path):
            print(f"[NER] Loading real Phase 2 model from {model_path}")
            _ner = Phase2NER(model_path=model_path)
        else:
            print("[NER] Model weights not found — using mock keyword NER (fallback)")
            _ner = Phase2NER(model_path=None)  # triggers mock mode
    except ImportError as e:
        print(f"[NER] Could not import Phase2NER ({e}) — using LLM zero-shot fallback")
        _ner = _FallbackNER()

    return _ner


def _get_linker():
    """Load entity linker with automatic mock fallback."""
    global _linker
    if _linker is not None:
        return _linker

    # Try real SapBERT linker first
    try:
        sapbert_index_dir = os.path.join(os.path.dirname(__file__), "..", "phase3_knowledge_graph", "sapbert_faiss_index")
        if os.path.isdir(sapbert_index_dir) and os.path.exists(os.path.join(sapbert_index_dir, "umls.faiss")):
            from spark_chatbot.phase3_knowledge_graph.entity_linker import EntityLinker
            print(f"[Linker] Loading real SapBERT FAISS index from {sapbert_index_dir}")
            _linker = EntityLinker()
            _linker.load_index(sapbert_index_dir)
        else:
            raise FileNotFoundError("SapBERT index not found")
    except (ImportError, FileNotFoundError, Exception) as e:
        print(f"[Linker] Real linker unavailable ({e}) — using inline MockEntityLinker")
        _linker = _InlineMockLinker()

    return _linker


def _get_graph():
    """Load the Phase 3 knowledge graph."""
    global _graph
    if _graph is not None:
        return _graph

    abs_path = os.path.abspath(GRAPH_PATH)
    if os.path.exists(abs_path):
        print(f"[Graph] Loading from {abs_path}")
        with open(abs_path, "rb") as f:
            _graph = pickle.load(f)
        print(f"[Graph] Loaded: {_graph.number_of_nodes()} nodes, {_graph.number_of_edges()} edges")
    else:
        print(f"[Graph] {abs_path} not found — using inline mock graph")
        _graph = _build_mock_graph()

    return _graph


def _get_embeddings():
    """Load Phase 4 node embeddings."""
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    abs_path = os.path.abspath(EMB_PATH)
    if os.path.exists(abs_path):
        with open(abs_path, "rb") as f:
            _embeddings = pickle.load(f)
        print(f"[Embeddings] Loaded {len(_embeddings)} CUI vectors")
    else:
        print(f"[Embeddings] {abs_path} not found — similarity search disabled")
        _embeddings = {}

    return _embeddings


def _get_patient_db():
    """Get the singleton PatientDB instance."""
    global _patient_db
    if _patient_db is not None:
        return _patient_db

    from spark_chatbot.phase4_graph_embeddings.patient_db import PatientDB
    _patient_db = PatientDB()
    print(f"[DB] SQLite database at {_patient_db.db_path}")
    return _patient_db


# ──────────────────────────────────────────────────────────────────────────────
# Inline mock entity linker (avoids importing update_graph.py → build_graph.py → pandas)
# ──────────────────────────────────────────────────────────────────────────────

class _InlineMockLinker:
    """Self-contained mock entity linker matching MockEntityLinker from update_graph.py."""
    MOCK_MAP = {
        "headache":        ("C0018681", "Headache"),
        "fever":           ("C0015967", "Fever"),
        "viral infection": ("C0042029", "Viral Infection"),
        "ibuprofen":       ("C0020740", "Ibuprofen"),
        "chest pain":      ("C0007787", "Chest Pain"),
        "shortness of breath": ("C0013404", "Dyspnea"),
        "ecg":             ("C0013516", "ECG"),
        "heart attack":    ("C0018787", "Heart Attack"),
        "type 2 diabetes": ("C0011854", "Diabetes Mellitus Type 2"),
        "diabetes":        ("C0011849", "Diabetes Mellitus"),
        "metformin":       ("C0025598", "Metformin"),
        "hypertension":    ("C0020538", "Hypertension"),
        "heart failure":   ("C0018801", "Heart Failure"),
        "asthma":          ("C0004096", "Asthma"),
        "migraine":        ("C0018193", "Migraine"),
        "stroke":          ("C0038454", "Stroke"),
        "nausea":          ("C0027497", "Nausea"),
        "cough":           ("C0010200", "Cough"),
        "fatigue":         ("C0015672", "Fatigue"),
        "dizziness":       ("C0012833", "Dizziness"),
        "vomiting":        ("C0042963", "Vomiting"),
        "aspirin":         ("C0004057", "Aspirin"),
        "insulin":         ("C0021641", "Insulin"),
        "pain":            ("C0030193", "Pain"),
        "wheezing":        ("C0043144", "Wheezing"),
        "pneumonia":       ("C0032285", "Pneumonia"),
        "copd":            ("C0024117", "COPD"),
        "mri":             ("C0024485", "MRI"),
        "ct scan":         ("C0040405", "CT Scan"),
        "blood test":      ("C0018787", "Blood Test"),
    }

    def link(self, text: str, top_k: int = 1) -> list[dict]:
        key = text.lower().strip()
        if key in self.MOCK_MAP:
            cui, name = self.MOCK_MAP[key]
            return [{"cui": cui, "name": name, "score": 1.0}]
        return [{"cui": f"UNKNOWN_{key[:8].upper()}", "name": text, "score": 0.0}]


import urllib.request
import json

class _FallbackNER:
    """Uses local Ollama for zero-shot NER, falling back to a hardcoded vocab if Ollama is unreachable."""
    _VOCAB = {
        "headache": "Symptom", "fever": "Symptom", "cough": "Symptom",
        "nausea": "Symptom", "fatigue": "Symptom", "dizziness": "Symptom",
        "chest pain": "Symptom", "shortness of breath": "Symptom",
        "pain": "Symptom", "vomiting": "Symptom", "wheezing": "Symptom",
        "diabetes": "Disease", "type 2 diabetes": "Disease",
        "hypertension": "Disease", "heart failure": "Disease",
        "asthma": "Disease", "migraine": "Disease", "stroke": "Disease",
        "viral infection": "Disease", "heart attack": "Disease",
        "pneumonia": "Disease", "copd": "Disease",
        "ibuprofen": "Medication", "metformin": "Medication",
        "aspirin": "Medication", "insulin": "Medication",
        "ecg": "Procedure", "mri": "Procedure", "ct scan": "Procedure",
        "blood test": "Procedure",
    }

    def extract(self, text: str) -> list[dict]:
        try:
            return self._extract_llm(text)
        except Exception as e:
            print(f"[NER] LLM zero-shot extraction failed ({e}). Falling back to dictionary.")
            return self._extract_dict(text)

    def _extract_llm(self, text: str) -> list[dict]:
        prompt = (
            "You are a clinical NER system. Extract medical conditions, symptoms, and medications from the text.\n"
            "Output ONLY a valid JSON array of objects with keys 'text' (exact phrase) and 'label' (Disease, Symptom, or Medication).\n"
            "Do not include any other text.\n"
            f"Text: {text}"
        )
        data = {
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())["response"]
            
        extracted = json.loads(resp)
        found = []
        text_lower = text.lower()
        
        # Handle different JSON shapes returned by the LLM
        if isinstance(extracted, dict):
            if "text" in extracted and "label" in extracted:
                extracted = [extracted]
            else:
                # sometimes LLMs wrap the JSON array in a key like {"entities": [...]}
                for val in extracted.values():
                    if isinstance(val, list):
                        extracted = val
                        break
                    
        if not isinstance(extracted, list):
            extracted = []

        used = set()
        for item in extracted:
            if not isinstance(item, dict): continue
            phrase = item.get("text", "")
            label = item.get("label", "Unknown")
            if not phrase: continue
            
            idx = text_lower.find(phrase.lower())
            if idx != -1:
                end = idx + len(phrase)
                positions = set(range(idx, end))
                if positions.isdisjoint(used):
                    found.append({
                        "text": text[idx:end], 
                        "label": label,
                        "start": idx, 
                        "end": end, 
                        "type_l2": "Unknown", 
                        "conf_l1": 0.95
                    })
                    used.update(positions)
        return sorted(found, key=lambda x: x["start"])

    def _extract_dict(self, text: str) -> list[dict]:
        text_lower = text.lower()
        found = []
        used = set()
        for phrase in sorted(self._VOCAB.keys(), key=len, reverse=True):
            start = 0
            while True:
                idx = text_lower.find(phrase, start)
                if idx == -1:
                    break
                end = idx + len(phrase)
                positions = set(range(idx, end))
                if positions.isdisjoint(used):
                    found.append({
                        "text": text[idx:end], "label": self._VOCAB[phrase],
                        "start": idx, "end": end, "type_l2": "Unknown", "conf_l1": 1.0,
                    })
                    used.update(positions)
                start = idx + 1
        return sorted(found, key=lambda x: x["start"])


# ──────────────────────────────────────────────────────────────────────────────
# Mock graph (last resort)
# ──────────────────────────────────────────────────────────────────────────────

def _build_mock_graph() -> nx.DiGraph:
    import networkx as nx
    G = nx.DiGraph()
    
    terms = [
        ("Hypertension", "Disease"), ("Type 2 Diabetes", "Disease"), ("Asthma", "Disease"), 
        ("Chest Pain", "Symptom"), ("Shortness of breath", "Symptom"), ("Cough", "Symptom"), 
        ("Fatigue", "Symptom"), ("Albuterol", "Medication"), ("Lisinopril", "Medication"),
        ("Myocardial Infarction", "Disease"), ("Stroke", "Disease"), ("Pneumonia", "Disease"), 
        ("Vomiting", "Symptom"), ("Nausea", "Symptom"), ("Dizziness", "Symptom"),
        ("Anxiety", "Disease"), ("Depression", "Disease"), ("Sertraline", "Medication"),
        ("Omeprazole", "Medication"), ("GERD", "Disease"), ("Heartburn", "Symptom"),
        ("Headache", "Symptom"), ("Fever", "Symptom"), ("Ibuprofen", "Medication"),
        ("Acetaminophen", "Medication"), ("Amoxicillin", "Medication"), ("Strep Throat", "Disease"),
        ("Sore Throat", "Symptom"), ("Arthritis", "Disease"), ("Joint Pain", "Symptom"),
        ("Diarrhea", "Symptom"), ("Food Poisoning", "Disease"), ("Insomnia", "Symptom"),
        ("Melatonin", "Medication"), ("Atorvastatin", "Medication"), ("High Cholesterol", "Disease")
    ]
    
    edges = [
        ("Lisinopril", "Hypertension", "treats"),
        ("Fatigue", "Type 2 Diabetes", "manifestation_of"),
        ("Shortness of breath", "Asthma", "manifestation_of"),
        ("Cough", "Asthma", "manifestation_of"),
        ("Albuterol", "Asthma", "treats"),
        ("Chest Pain", "Myocardial Infarction", "manifestation_of"),
        ("Shortness of breath", "Myocardial Infarction", "manifestation_of"),
        ("Cough", "Pneumonia", "manifestation_of"),
        ("Fever", "Pneumonia", "manifestation_of"),
        ("Amoxicillin", "Pneumonia", "treats"),
        ("Heartburn", "GERD", "manifestation_of"),
        ("Omeprazole", "GERD", "treats"),
        ("Ibuprofen", "Headache", "treats"),
        ("Acetaminophen", "Headache", "treats"),
        ("Acetaminophen", "Fever", "treats"),
        ("Sore Throat", "Strep Throat", "manifestation_of"),
        ("Fever", "Strep Throat", "manifestation_of"),
        ("Amoxicillin", "Strep Throat", "treats"),
        ("Joint Pain", "Arthritis", "manifestation_of"),
        ("Ibuprofen", "Arthritis", "treats"),
        ("Vomiting", "Food Poisoning", "manifestation_of"),
        ("Diarrhea", "Food Poisoning", "manifestation_of"),
        ("Nausea", "Food Poisoning", "manifestation_of"),
        ("Chest Pain", "Anxiety", "manifestation_of"),
        ("Shortness of breath", "Anxiety", "manifestation_of"),
        ("Fatigue", "Depression", "manifestation_of"),
        ("Insomnia", "Depression", "manifestation_of"),
        ("Sertraline", "Depression", "treats"),
        ("Sertraline", "Anxiety", "treats"),
        ("Atorvastatin", "High Cholesterol", "treats"),
    ]

    try:
        linker = _get_linker()
        term_to_cui = {}
        for term, t_type in terms:
            res = linker.link(term, top_k=1)
            if res:
                cui = res[0]["cui"]
                name = res[0]["name"]
                term_to_cui[term] = cui
                if not G.has_node(cui):
                    G.add_node(cui, name=name, type_l1=t_type, type_l2="General", tui="T000")

        for src, tgt, rel in edges:
            if src in term_to_cui and tgt in term_to_cui:
                G.add_edge(term_to_cui[src], term_to_cui[tgt], rel=rel)
    except Exception as e:
        print(f"[Graph] Error building expanded mock graph: {e}")
        # Simplest possible fallback if linker crashes during startup
        G.add_node("C0018681", name="Headache", type_l1="Symptom")

    return G


# ──────────────────────────────────────────────────────────────────────────────
# Graph context helpers
# ──────────────────────────────────────────────────────────────────────────────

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
    """Cosine similarity search over in-memory embeddings."""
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

def build_patient_subgraph(raw_text: str, patient_id: str = None) -> dict:
    """
    Entry point for Phase 5's Ollama CoT prompt builder.

    1. Extract entities via Phase 2 NER (real model or mock fallback)
    2. Link entities to UMLS CUIs
    3. Fetch 1-hop KG context + FAISS similar concepts
    4. Score nodes (direct/neighbour/similar)
    5. Persist to SQLite via PatientDB
    6. Return the full accumulated subgraph context

    Args:
        raw_text:    Patient's raw query string
        patient_id:  Patient session ID (auto-generated if None)

    Returns:
        {
            "patient_id": str,
            "input_text": str,
            "new_entities": [...],
            "subgraph_context": [...],  # full accumulated context for LLM
            "node_count": int,
            "edge_count": int,
        }
    """
    if patient_id is None:
        patient_id = str(uuid.uuid4())

    ner        = _get_ner()
    linker     = _get_linker()
    G          = _get_graph()
    embeddings = _get_embeddings()
    db         = _get_patient_db()

    # ── Step 1: NER extraction ────────────────────────────────────────────
    raw_entities = ner.extract(raw_text)
    if not raw_entities:
        full_context = db.get_subgraph_json(patient_id)
        if full_context["node_count"] > 0:
            return {
                "patient_id":       patient_id,
                "input_text":       raw_text,
                "new_entities":     [],
                "subgraph_context": full_context["subgraph_context"],
                "node_count":       full_context["node_count"],
                "edge_count":       full_context["edge_count"],
            }
        else:
            return {
                "patient_id": patient_id,
                "input_text": raw_text,
                "new_entities": [],
                "error": "No entities recognised by NER",
                "subgraph_context": [],
                "node_count": 0,
                "edge_count": 0,
            }

    print(f"[NER] Extracted {len(raw_entities)} entities: {[e['text'] for e in raw_entities]}")

    # ── Step 2: Link to CUIs ─────────────────────────────────────────────
    linked_entities = []
    for ent in raw_entities:
        results = linker.link(ent["text"], top_k=1)
        if not results or results[0].get("score", 0) < 0.3:
            print(f"  [SKIP] Could not link '{ent['text']}'")
            continue
        best = results[0]
        linked_entities.append({
            "text":       ent["text"],
            "label":      ent["label"],
            "type_l2":    ent.get("type_l2", "Unknown"),
            "cui":        best["cui"],
            "cui_name":   best["name"],
            "link_score": best["score"],
        })
        print(f"  [LINK] '{ent['text']}' → {best['cui']} ({best['name']}) score={best['score']:.2f}")

    if not linked_entities:
        return {
            "patient_id": patient_id,
            "input_text": raw_text,
            "new_entities": [],
            "error": "No entities could be linked to UMLS CUIs",
            "subgraph_context": [],
            "node_count": 0,
            "edge_count": 0,
        }

    # ── Step 3 + 4: Build subgraph nodes and edges with scoring ───────────
    new_nodes = []
    new_edges = []
    seen_cuis = set()

    for entity in linked_entities:
        cui = entity["cui"]
        link_score = entity["link_score"]

        # Direct mention node
        node_data = G.nodes.get(cui, {})
        new_nodes.append({
            "cui":     cui,
            "name":    entity["cui_name"],
            "type_l1": entity["label"],
            "type_l2": node_data.get("type_l2", entity.get("type_l2", "Unknown")),
            "source":  "direct",
            "relevance": round(link_score, 4),
        })
        seen_cuis.add(cui)

        # 1-hop neighbours
        gc = get_graph_context(G, cui)
        for out_rel in gc.get("outgoing", []):
            tgt_cui = out_rel["target_cui"]
            if tgt_cui not in seen_cuis:
                tgt_data = G.nodes.get(tgt_cui, {})
                new_nodes.append({
                    "cui":     tgt_cui,
                    "name":    out_rel["target_name"],
                    "type_l1": out_rel["target_type"],
                    "type_l2": tgt_data.get("type_l2", "Unknown"),
                    "source":  "neighbour",
                    "relevance": round(0.8 * link_score, 4),
                })
                seen_cuis.add(tgt_cui)
            new_edges.append({
                "source_cui": cui,
                "target_cui": tgt_cui,
                "rel":        out_rel["rel"],
            })

        for in_rel in gc.get("incoming", []):
            src_cui = in_rel["source_cui"]
            if src_cui not in seen_cuis:
                src_data = G.nodes.get(src_cui, {})
                new_nodes.append({
                    "cui":     src_cui,
                    "name":    in_rel["source_name"],
                    "type_l1": in_rel["source_type"],
                    "type_l2": src_data.get("type_l2", "Unknown"),
                    "source":  "neighbour",
                    "relevance": round(0.8 * link_score, 4),
                })
                seen_cuis.add(src_cui)
            new_edges.append({
                "source_cui": src_cui,
                "target_cui": cui,
                "rel":        in_rel["rel"],
            })

        # FAISS similar concepts
        similar = faiss_similar(embeddings, cui, top_k=3)
        for s in similar:
            s_cui = s["cui"]
            if s_cui not in seen_cuis:
                s_data = G.nodes.get(s_cui, {})
                new_nodes.append({
                    "cui":     s_cui,
                    "name":    s_data.get("name", s_cui),
                    "type_l1": s_data.get("type_l1", "Unknown"),
                    "type_l2": s_data.get("type_l2", "Unknown"),
                    "source":  "similar",
                    "relevance": round(s["score"], 4),
                })
                seen_cuis.add(s_cui)

    # ── Step 5: Persist to SQLite ─────────────────────────────────────────
    db.merge_subgraph(patient_id, new_nodes, new_edges)
    print(f"[DB] Merged {len(new_nodes)} nodes, {len(new_edges)} edges for patient {patient_id}")

    # ── Step 6: Return full accumulated subgraph ──────────────────────────
    full_context = db.get_subgraph_json(patient_id)

    return {
        "patient_id":       patient_id,
        "input_text":       raw_text,
        "new_entities":     [e["text"] for e in linked_entities],
        "subgraph_context": full_context["subgraph_context"],
        "node_count":       full_context["node_count"],
        "edge_count":       full_context["edge_count"],
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patient Subgraph Builder")
    parser.add_argument("--text", type=str,
                        default="I have a severe headache and a fever. I took ibuprofen.",
                        help="Raw patient query text")
    parser.add_argument("--patient-id", type=str, default=None,
                        help="Patient session ID (auto-generated if absent)")
    args = parser.parse_args()

    result = build_patient_subgraph(args.text, patient_id=args.patient_id)

    print("\n" + "=" * 60)
    print("PATIENT SUBGRAPH CONTEXT (Phase 5 Ollama input)")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print(f"\n✓ Patient subgraph built: {result['node_count']} nodes, {result['edge_count']} edges")
    print(f"  Patient ID: {result['patient_id']}")
