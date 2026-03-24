
import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx

import sys
sys.path.insert(0, str(Path(__file__).parent))
from entity_linker import EntityLinker, DEFAULT_INDEX_DIR
from build_graph import KnowledgeGraphBuilder, L1_TO_L2_DEFAULTS, TUI_TO_L1, OUTPUT_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


COOCCURRENCE_RULES: Dict[Tuple[str, str], str] = {
    ("Symptom",    "Disease"):    "manifestation_of",
    ("Medication", "Disease"):    "treats",
    ("Medication", "Symptom"):    "treats",
    ("Procedure",  "Disease"):    "treats",
    ("Procedure",  "Symptom"):    "treats",
    ("Disease",    "Symptom"):    "causes",
}



class MockEntityLinker:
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
        "metformin":        ("C0025598", "Metformin"),
    }

    CUI_TO_L1 = {
        "C0018681": "Symptom",    "C0015967": "Symptom",
        "C0007787": "Symptom",    "C0013404": "Symptom",
        "C0042029": "Disease",    "C0018787": "Disease",
        "C0011854": "Disease",    "C0020740": "Medication",
        "C0025598": "Medication", "C0013516": "Procedure",
    }

    def link(self, text: str, top_k: int = 1) -> List[Dict]:
        key = text.lower().strip()
        if key in self.MOCK_MAP:
            cui, name = self.MOCK_MAP[key]
            return [{"cui": cui, "name": name, "score": 1.0}]
        return [{"cui": f"UNKNOWN_{key[:8].upper()}", "name": text, "score": 0.0}]



class GraphUpdater:

    def __init__(
        self,
        graph_dir: Path = OUTPUT_DIR,
        linker: Optional[object] = None,
        mock: bool = False,
    ):
        self.graph_dir = Path(graph_dir)
        self.mock = mock

        graph_path = self.graph_dir / "knowledge_graph.gpickle"
        if graph_path.exists():
            logger.info("Loading existing graph from %s …", graph_path)
            with open(graph_path, "rb") as f:
                self.G: nx.DiGraph = pickle.load(f)
            logger.info("  → %d nodes, %d edges", self.G.number_of_nodes(), self.G.number_of_edges())
        else:
            logger.warning("No existing graph found — starting with empty graph.")
            self.G = nx.DiGraph()

        if mock:
            logger.info("Using MockEntityLinker (offline dev mode)")
            self.linker = MockEntityLinker()
        elif linker is not None:
            self.linker = linker
        else:
            raise ValueError("Provide a linker instance or use --mock flag.")


    def _resolve_entity(self, text: str, label: str) -> Optional[Dict]:
        results = self.linker.link(text, top_k=1)
        if not results:
            return None
        best = results[0]
        if best["score"] < 0.5:
            logger.debug("Low-confidence link for %r (score=%.2f) — skipped", text, best["score"])
            return None

        label_to_l1 = {
            "Disease":   "Disease",
            "Symptom":   "Symptom",
            "Medication":"Medication",
            "Procedure": "Procedure",
            "HCA":       "HealthCareActivity",
        }
        l1 = label_to_l1.get(label, "Unknown")
        l2 = L1_TO_L2_DEFAULTS.get(l1, "Unknown")

        tui_map = {
            "Disease":   "T047", "Symptom": "T184",
            "Medication":"T121", "Procedure": "T060",
            "HealthCareActivity": "T058",
        }

        return {
            "cui":    best["cui"],
            "name":   best["name"],
            "type_l1": l1,
            "type_l2": l2,
            "tui":    tui_map.get(l1, ""),
            "score":  best["score"],
        }

    def _upsert_node(self, cui: str, name: str, tui: str, type_l1: str, type_l2: str):
        if cui not in self.G:
            self.G.add_node(
                cui,
                name=name, tui=tui,
                type_l1=type_l1, type_l2=type_l2,
                sources=["ANNOTATED"],
            )
        else:
            existing = self.G.nodes[cui].get("sources", [])
            if "ANNOTATED" not in existing:
                self.G.nodes[cui]["sources"] = existing + ["ANNOTATED"]

    def _infer_edges(self, resolved_entities: List[Dict]):
        for i, src in enumerate(resolved_entities):
            for tgt in resolved_entities[i + 1:]:
                pair = (src["type_l1"], tgt["type_l1"])
                if pair in COOCCURRENCE_RULES:
                    rel = COOCCURRENCE_RULES[pair]
                    if not self.G.has_edge(src["cui"], tgt["cui"]):
                        self.G.add_edge(
                            src["cui"], tgt["cui"],
                            rel=rel,
                            source_vocab="COOCCURRENCE",
                            confidence=0.7,
                        )
                rev_pair = (tgt["type_l1"], src["type_l1"])
                if rev_pair in COOCCURRENCE_RULES:
                    rel = COOCCURRENCE_RULES[rev_pair]
                    if not self.G.has_edge(tgt["cui"], src["cui"]):
                        self.G.add_edge(
                            tgt["cui"], src["cui"],
                            rel=rel,
                            source_vocab="COOCCURRENCE",
                            confidence=0.7,
                        )


    def update_from_file(self, annotated_json_path: str):
        logger.info("Loading annotated data from %s …", annotated_json_path)
        with open(annotated_json_path) as f:
            data = json.load(f)

        added_nodes = 0
        added_edges_before = self.G.number_of_edges()

        for entry in data:
            dialogue_id = entry.get("dialogue_id", "?")
            entities = entry.get("annotations", {}).get("entities", [])

            resolved = []
            for ent in entities:
                text  = ent.get("text", "")
                label = ent.get("label", "Unknown")
                info  = self._resolve_entity(text, label)
                if info is None:
                    logger.debug("[dialogue %s] Could not link %r — skipped", dialogue_id, text)
                    continue

                self._upsert_node(
                    info["cui"], info["name"],
                    info["tui"], info["type_l1"], info["type_l2"],
                )
                added_nodes += 1
                resolved.append(info)

            self._infer_edges(resolved)
            logger.info("[dialogue %s] resolved %d / %d entities",
                        dialogue_id, len(resolved), len(entities))

        added_edges = self.G.number_of_edges() - added_edges_before
        logger.info(
            "Update complete — nodes now: %d | new edges: %d | total edges: %d",
            self.G.number_of_nodes(), added_edges, self.G.number_of_edges(),
        )

    def save(self):
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        graph_path = self.graph_dir / "knowledge_graph.gpickle"
        with open(graph_path, "wb") as f:
            pickle.dump(self.G, f)
        logger.info("Updated graph saved to %s", graph_path)

    def print_stats(self):
        G = self.G
        print("\n── Updated Graph Stats ────────────────────────────────")
        print(f"  Nodes : {G.number_of_nodes()}")
        print(f"  Edges : {G.number_of_edges()}")
        by_type = {}
        for _, d in G.nodes(data=True):
            by_type[d.get("type_l1", "?")] = by_type.get(d.get("type_l1", "?"), 0) + 1
        for t, cnt in sorted(by_type.items()):
            print(f"    {t:<26} {cnt} nodes")
        by_rel = {}
        for _, _, d in G.edges(data=True):
            by_rel[d.get("rel", "?")] = by_rel.get(d.get("rel", "?"), 0) + 1
        for r, cnt in sorted(by_rel.items()):
            print(f"    {r:<26} {cnt} edges")
        print("────────────────────────────────────────────────────────\n")



def main():
    parser = argparse.ArgumentParser(description="Phase 3 — Incrementally update Knowledge Graph")
    parser.add_argument("--graph",  type=str, default=str(OUTPUT_DIR),
                        help="Directory containing knowledge_graph.gpickle")
    parser.add_argument("--linker", type=str, default=str(DEFAULT_INDEX_DIR),
                        help="Directory containing sapbert_faiss_index")
    parser.add_argument("--data",   type=str, default="meddialog_annotated.json",
                        help="Path to annotated JSON file to merge")
    parser.add_argument("--mock",   action="store_true",
                        help="Use mock linker (no SapBERT download needed)")
    args = parser.parse_args()

    if args.mock:
        updater = GraphUpdater(graph_dir=Path(args.graph), mock=True)
    else:
        linker = EntityLinker()
        linker.load_index(args.linker)
        updater = GraphUpdater(graph_dir=Path(args.graph), linker=linker)

    updater.update_from_file(args.data)
    updater.print_stats()
    updater.save()


if __name__ == "__main__":
    main()
