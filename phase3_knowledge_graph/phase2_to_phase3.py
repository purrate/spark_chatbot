"""
phase2_to_phase3.py  — Phase 2 → Phase 3 Bridge
-------------------------------------------------
Connects the Phase 2 HierarchicalBioBert NER model output directly to the
Phase 3 Knowledge Graph + Entity Linker.

Flow:
  Raw text  →  [Phase 2 NER]  →  entity text spans + L1 labels
            →  [Entity Linker]  →  UMLS CUIs
            →  [Phase 3 Graph]  →  neighbourhood context
            →  structured JSON ready for Phase 4/5 LLM pipeline

Usage:
  # Mock mode (no model weights needed — uses rule-based NER)
  python phase3_knowledge_graph/phase2_to_phase3.py --mock \\
         --text "Patient has severe headache and fever. Doctor prescribed ibuprofen."

  # Real mode (requires saved model from Phase 2 Colab training)
  python phase3_knowledge_graph/phase2_to_phase3.py \\
         --model phase2_ner_model/biobert_hierarchical_ner \\
         --text "Patient has type 2 diabetes and takes metformin."

Dependencies:
    pip install transformers torch networkx
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Optional, Any

import torch
import networkx as nx

# Add parent directory to sys.path so we can import Phase 3 modules
sys.path.insert(0, str(Path(__file__).parent))
from entity_linker import EntityLinker, DEFAULT_INDEX_DIR
from build_graph import OUTPUT_DIR

# ─── Label maps (must match train_ner.py) ────────────────────────────────────

L1_ID2LABEL = {
    0: "O",
    1: "Disease",
    2: "Symptom",
    3: "Medication",
    4: "Procedure",
}

L2_ID2LABEL = {
    0: "O",
    1: "Active Condition",
    2: "Medical History",
    3: "Pathologic Function",
    4: "Primary Symptom",
    5: "Associated Pain",
    6: "Prescription Drug",
    7: "OTC",
    8: "Administration Route",
    9: "Diagnostic Test",
    10: "Therapeutic Surgery",
}


# ─── Phase 2 NER wrapper ──────────────────────────────────────────────────────

class Phase2NER:
    """
    Wraps the HierarchicalBioBert model from Phase 2 to produce entity spans.

    If model_path is None, falls back to a simple keyword-based mock NER
    so the pipeline can be tested without Colab-trained weights.
    """

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model     = None
        self._mock     = (model_path is None)

        if not self._mock:
            self._load_model()

    def _load_model(self):
        """Load the Phase 2 model weights from disk."""
        from transformers import AutoTokenizer
        from safetensors.torch import load_file

        parent_dir = Path(__file__).parent.parent
        sys.path.insert(0, str(parent_dir))
        try:
            from train_ner import HierarchicalBioBert, HierarchicalNERConfig

            print(f"Loading Phase 2 NER model from {self.model_path} …")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            # Create model architecture (loads Bio_ClinicalBERT base weights)
            config = HierarchicalNERConfig()
            self.model = HierarchicalBioBert(config)

            # Load our fine-tuned weights on top (avoids meta-device conflict)
            weights_path = Path(self.model_path) / "model.safetensors"
            if weights_path.exists():
                state_dict = load_file(str(weights_path))
                self.model.load_state_dict(state_dict, strict=False)
                print("✓ Loaded fine-tuned weights (safetensors)")
            else:
                weights_path = Path(self.model_path) / "pytorch_model.bin"
                if weights_path.exists():
                    state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                    self.model.load_state_dict(state_dict, strict=False)
                    print("✓ Loaded fine-tuned weights (pytorch)")

            self.model.to(self.device)
            self.model.eval()
            print("Phase 2 NER model loaded ✅")
        except Exception as e:
            print(f"[WARN] Could not load Phase 2 model: {e}")
            print("[WARN] Falling back to mock NER.")
            self._mock = True

    # ── Mock NER (keyword-based fallback) ─────────────────────────────────

    # Rough clinical keyword vocabulary for mock mode
    _MOCK_VOCAB = {
        # Symptoms
        "headache":"Symptom", "fever":"Symptom", "cough":"Symptom",
        "dyspnea":"Symptom", "fatigue":"Symptom", "nausea":"Symptom",
        "vomiting":"Symptom", "dizziness":"Symptom", "chest pain":"Symptom",
        "shortness of breath":"Symptom", "palpitations":"Symptom",
        "polyuria":"Symptom", "polydipsia":"Symptom", "vertigo":"Symptom",
        "wheezing":"Symptom", "pain":"Symptom",
        # Diseases
        "diabetes":"Disease", "type 2 diabetes":"Disease", "type 1 diabetes":"Disease",
        "hypertension":"Disease", "heart failure":"Disease", "asthma":"Disease",
        "copd":"Disease", "pneumonia":"Disease", "stroke":"Disease",
        "migraine":"Disease", "epilepsy":"Disease", "obesity":"Disease",
        "atrial fibrillation":"Disease", "heart attack":"Disease",
        "myocardial infarction":"Disease", "viral infection":"Disease",
        "hypothyroidism":"Disease", "hyperthyroidism":"Disease",
        "urinary tract infection":"Disease", "uti":"Disease",
        # Medications
        "ibuprofen":"Medication", "metformin":"Medication", "aspirin":"Medication",
        "atorvastatin":"Medication", "lisinopril":"Medication", "digoxin":"Medication",
        "warfarin":"Medication", "insulin":"Medication", "levothyroxine":"Medication",
        "amiodarone":"Medication", "albuterol":"Medication", "salbutamol":"Medication",
        "carbamazepine":"Medication", "metoprolol":"Medication", "amlodipine":"Medication",
        "penicillin":"Medication", "ciprofloxacin":"Medication",
        # Procedures
        "ecg":"Procedure", "mri":"Procedure", "ct scan":"Procedure",
        "angiography":"Procedure", "spirometry":"Procedure",
        "blood test":"Procedure", "urinalysis":"Procedure",
        "pulmonary function test":"Procedure", "hba1c":"Procedure",
        "complete blood count":"Procedure", "cbc":"Procedure",
    }

    def _mock_extract(self, text: str) -> List[Dict]:
        """Simple longest-match keyword NER."""
        text_lower = text.lower()
        found = []
        # Greedy longest match
        used_positions = set()
        for phrase in sorted(self._MOCK_VOCAB.keys(), key=len, reverse=True):
            start = 0
            while True:
                idx = text_lower.find(phrase, start)
                if idx == -1:
                    break
                end = idx + len(phrase)
                positions = set(range(idx, end))
                if positions.isdisjoint(used_positions):
                    found.append({
                        "text":    text[idx:end],
                        "label":   self._MOCK_VOCAB[phrase],
                        "start":   idx,
                        "end":     end,
                        "type_l2": "Unknown",
                        "conf_l1": 1.0,
                    })
                    used_positions.update(positions)
                start = idx + 1
        return sorted(found, key=lambda x: x["start"])

    # ── Real NER (HierarchicalBioBert model) ──────────────────────────────

    def _model_extract(self, text: str) -> List[Dict]:
        """
        Run HierarchicalBioBert on one text string and decode BIO spans.

        The model outputs:
          logits_level_1: [batch, seq_len, 5]   → B/I/O + DIS/SYM/MED/PRO
          logits_level_2: [batch, seq_len, 11]  → sub-type within L1

        We use argmax and a simple BIO span decoder.
        """
        tokenized = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            return_offsets_mapping=True,
        )
        offset_mapping = tokenized.pop("offset_mapping")[0].tolist()
        tokenized = {k: v.to(self.device) for k, v in tokenized.items()}

        with torch.no_grad():
            output = self.model(**tokenized)

        preds_l1 = output["logits_level_1"][0].argmax(dim=-1).cpu().tolist()
        preds_l2 = output["logits_level_2"][0].argmax(dim=-1).cpu().tolist()

        # Decode spans from subword tokens
        entities = []
        current_span = None

        for i, (l1_id, l2_id) in enumerate(zip(preds_l1, preds_l2)):
            label = L1_ID2LABEL.get(l1_id, "O")
            l2    = L2_ID2LABEL.get(l2_id, "O")
            start_char, end_char = offset_mapping[i]

            if start_char == end_char:          # special token [CLS], [SEP]
                if current_span:
                    entities.append(current_span)
                    current_span = None
                continue

            if label == "O":
                if current_span:
                    entities.append(current_span)
                    current_span = None
            else:
                if current_span and current_span["label"] == label:
                    # Extend current span
                    current_span["end"]  = end_char
                    current_span["text"] = text[current_span["start"]:end_char]
                else:
                    if current_span:
                        entities.append(current_span)
                    current_span = {
                        "text":    text[start_char:end_char],
                        "label":   label,
                        "type_l2": l2,
                        "start":   start_char,
                        "end":     end_char,
                        "conf_l1": float(output["logits_level_1"][0][i].softmax(dim=-1).max()),
                    }

        if current_span:
            entities.append(current_span)

        return entities

    # ── Public API ─────────────────────────────────────────────────────────

    def extract(self, text: str) -> List[Dict]:
        """
        Extract clinical entities from raw text.

        Returns:
          List of dicts: [{"text", "label", "type_l2", "start", "end", "conf_l1"}, ...]
        """
        if self._mock:
            return self._mock_extract(text)
        return self._model_extract(text)


# ─── Graph query helpers ──────────────────────────────────────────────────────

def query_graph(G: nx.DiGraph, cui: str, hops: int = 1) -> Dict[str, Any]:
    """
    Return the immediate neighbourhood of a CUI node in the graph.

    Args:
        G:    Knowledge graph
        cui:  UMLS CUI to look up
        hops: Number of hops to traverse (1 = direct neighbours only)

    Returns:
        {"node": {...}, "outgoing": [...], "incoming": [...]}
    """
    if cui not in G:
        return {"node": None, "outgoing": [], "incoming": []}

    node_data = dict(G.nodes[cui])

    outgoing = []
    for _, tgt, data in G.out_edges(cui, data=True):
        outgoing.append({
            "rel":    data.get("rel"),
            "target_cui":  tgt,
            "target_name": G.nodes[tgt].get("name", tgt),
            "target_type": G.nodes[tgt].get("type_l1", "?"),
        })

    incoming = []
    for src, _, data in G.in_edges(cui, data=True):
        incoming.append({
            "rel":    data.get("rel"),
            "source_cui":  src,
            "source_name": G.nodes[src].get("name", src),
            "source_type": G.nodes[src].get("type_l1", "?"),
        })

    return {"node": node_data, "outgoing": outgoing, "incoming": incoming}


# ─── Full pipeline ────────────────────────────────────────────────────────────

class Phase2to3Pipeline:
    """
    End-to-end bridge: raw text → NER → entity linking → graph context.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        linker_dir: Path = DEFAULT_INDEX_DIR,
        graph_dir:  Path = OUTPUT_DIR,
        mock_linker: bool = False,
    ):
        # Phase 2 NER
        self.ner = Phase2NER(model_path=model_path)

        # Entity linker
        if mock_linker or model_path is None:
            from update_graph import MockEntityLinker
            self.linker = MockEntityLinker()
            print("Using MockEntityLinker for entity resolution.")
        else:
            self.linker = EntityLinker()
            self.linker.load_index(linker_dir)

        # Phase 3 graph
        graph_path = Path(graph_dir) / "knowledge_graph.gpickle"
        if not graph_path.exists():
            print(f"[ERROR] Graph not found at {graph_path}. Run build_graph.py --mock first.")
            sys.exit(1)
        with open(graph_path, "rb") as f:
            self.G: nx.DiGraph = pickle.load(f)
        print(f"Graph loaded: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")

    def run(self, text: str) -> Dict[str, Any]:
        """
        Process a raw clinical text string end-to-end.

        Returns a structured result dict ready for Phase 4/5:
        {
          "input_text": str,
          "entities": [
            {
              "text":      "ibuprofen",
              "label":     "Medication",
              "cui":       "C0020740",
              "cui_name":  "Ibuprofen",
              "link_score": 1.0,
              "graph_context": {
                 "outgoing": [...],    # what this concept treats / causes
                 "incoming": [...],    # what manifests as / causes this concept
              }
            }, ...
          ]
        }
        """
        print(f"\nProcessing: {text!r}")

        # Step 1 — Phase 2 NER
        raw_entities = self.ner.extract(text)
        print(f"  NER found {len(raw_entities)} entities:")
        for e in raw_entities:
            print(f"    [{e['label']}] {e['text']!r}  (conf={e.get('conf_l1',1.0):.2f})")

        # Step 2 — Entity linking
        results = []
        for ent in raw_entities:
            linked = self.linker.link(ent["text"], top_k=1)
            if not linked or linked[0]["score"] < 0.4:
                print(f"  [SKIP] Could not link {ent['text']!r}")
                continue
            best = linked[0]

            # Step 3 — Graph context lookup
            ctx = query_graph(self.G, best["cui"])
            results.append({
                "text":         ent["text"],
                "label":        ent["label"],
                "type_l2":      ent.get("type_l2", "Unknown"),
                "cui":          best["cui"],
                "cui_name":     best["name"],
                "link_score":   best["score"],
                "graph_context": {
                    "in_graph":   ctx["node"] is not None,
                    "outgoing":   ctx["outgoing"],
                    "incoming":   ctx["incoming"],
                }
            })

        output = {"input_text": text, "entities": results}
        return output


# ─── Pretty printer ──────────────────────────────────────────────────────────

def pretty_print(result: Dict):
    print("\n" + "═" * 60)
    print(f"INPUT: {result['input_text']}")
    print("═" * 60)
    for ent in result["entities"]:
        ctx = ent["graph_context"]
        print(f"\n  ▶ {ent['text']!r}  [{ent['label']}]")
        print(f"      CUI       : {ent['cui']}  ({ent['cui_name']})")
        print(f"      Link score: {ent['link_score']:.3f}")
        print(f"      In graph  : {ctx['in_graph']}")
        if ctx["outgoing"]:
            print("      Outgoing edges (this concept →):")
            for e in ctx["outgoing"][:5]:
                print(f"        —[{e['rel']}]→ {e['target_name']} ({e['target_type']})")
        if ctx["incoming"]:
            print("      Incoming edges (→ this concept):")
            for e in ctx["incoming"][:5]:
                print(f"        ←[{e['rel']}]— {e['source_name']} ({e['source_type']})")
    print("\n" + "═" * 60)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2 → Phase 3 Bridge Pipeline")
    parser.add_argument("--text",   type=str, required=True,
                        help="Raw clinical text to process")
    parser.add_argument("--model",  type=str, default=None,
                        help="Path to Phase 2 trained model dir (optional, mock if absent)")
    parser.add_argument("--linker", type=str, default=str(DEFAULT_INDEX_DIR),
                        help="Path to SapBERT+FAISS index dir")
    parser.add_argument("--graph",  type=str, default=str(OUTPUT_DIR),
                        help="Path to Phase 3 graph directory")
    parser.add_argument("--mock",   action="store_true",
                        help="Use mock NER + mock linker (no model weights needed)")
    parser.add_argument("--json",   action="store_true",
                        help="Output raw JSON instead of pretty-print")
    args = parser.parse_args()

    pipeline = Phase2to3Pipeline(
        model_path  = None if args.mock else args.model,
        linker_dir  = Path(args.linker),
        graph_dir   = Path(args.graph),
        mock_linker = args.mock or (args.model is None),
    )

    result = pipeline.run(args.text)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        pretty_print(result)


if __name__ == "__main__":
    main()
