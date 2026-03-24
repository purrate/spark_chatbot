
import argparse
import csv
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


TUI_TO_L1: Dict[str, str] = {
    "T047": "Disease",
    "T184": "Symptom",
    "T121": "Medication",
    "T200": "Medication",
    "T060": "Procedure",
    "T061": "Procedure",
    "T058": "HealthCareActivity",
}

L1_TO_L2_DEFAULTS: Dict[str, str] = {
    "Disease":            "Active Condition",
    "Symptom":            "Primary Symptom",
    "Medication":         "Prescription Drug",
    "Procedure":          "Diagnostic Test",
    "HealthCareActivity": "N/A",
}

RELA_TO_EDGE: Dict[str, str] = {
    "manifestation_of":    "manifestation_of",
    "may_treat":           "treats",
    "treats":              "treats",
    "has_treatment":       "treats",
    "causes":              "causes",
    "cause_of":            "causes",
    "affects":             "causes",
    "contraindicated_with":"contraindicates",
    "may_contraindicate":  "contraindicates",
}

OUTPUT_DIR = Path("phase3_knowledge_graph")



class KnowledgeGraphBuilder:

    def __init__(self):
        self.G: nx.DiGraph = nx.DiGraph()


    def add_node(
        self,
        cui: str,
        name: str,
        tui: str,
        type_l1: str,
        type_l2: Optional[str] = None,
        sources: Optional[List[str]] = None,
    ):
        if cui in self.G:
            existing = self.G.nodes[cui].get("sources", [])
            merged = list(set(existing + (sources or [])))
            self.G.nodes[cui]["sources"] = merged
            return

        self.G.add_node(
            cui,
            name=name,
            tui=tui,
            type_l1=type_l1,
            type_l2=type_l2 or L1_TO_L2_DEFAULTS.get(type_l1, "Unknown"),
            sources=sources or [],
        )

    def add_edge(
        self,
        src_cui: str,
        tgt_cui: str,
        rel: str,
        source_vocab: str = "UMLS",
        confidence: float = 1.0,
    ):
        if src_cui not in self.G or tgt_cui not in self.G:
            return
        if self.G.has_edge(src_cui, tgt_cui):
            return
        self.G.add_edge(
            src_cui,
            tgt_cui,
            rel=rel,
            source_vocab=source_vocab,
            confidence=confidence,
        )


    def load_mrconso(self, mrconso_path: str, language: str = "ENG"):
        logger.info("Parsing MRCONSO.RRF …")
        kept = 0
        with open(mrconso_path, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("|")
                if len(cols) < 15:
                    continue
                cui  = cols[0]
                lat  = cols[1]
                ts   = cols[2]
                stt  = cols[4]
                ispref = cols[6]
                sab  = cols[11]
                name = cols[14]

                if lat != language:
                    continue
                if ts != "P" or stt != "PF" or ispref != "Y":
                    continue

                self.add_node(cui, name, tui="", type_l1="Unknown", sources=[sab])
                kept += 1

        logger.info("MRCONSO: kept %d preferred English concepts", kept)

    def load_mrsty(self, mrsty_path: str):
        logger.info("Parsing MRSTY.RRF …")
        updated = 0
        with open(mrsty_path, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("|")
                if len(cols) < 2:
                    continue
                cui = cols[0]
                tui = cols[1]
                if cui not in self.G:
                    continue
                if tui not in TUI_TO_L1:
                    continue
                if self.G.nodes[cui]["type_l1"] == "Unknown":
                    l1 = TUI_TO_L1[tui]
                    self.G.nodes[cui]["tui"]    = tui
                    self.G.nodes[cui]["type_l1"] = l1
                    self.G.nodes[cui]["type_l2"] = L1_TO_L2_DEFAULTS[l1]
                    updated += 1

        before = self.G.number_of_nodes()
        to_remove = [n for n, d in self.G.nodes(data=True) if d["type_l1"] == "Unknown"]
        self.G.remove_nodes_from(to_remove)
        logger.info(
            "MRSTY: typed %d nodes | pruned %d non-clinical | remaining %d",
            updated, len(to_remove), self.G.number_of_nodes()
        )

    def load_mrrel(self, mrrel_path: str):
        logger.info("Parsing MRREL.RRF …")
        added = 0
        with open(mrrel_path, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("|")
                if len(cols) < 11:
                    continue
                cui1 = cols[0]
                cui2 = cols[4]
                rela = cols[7]
                sab  = cols[10]

                if rela not in RELA_TO_EDGE:
                    continue

                edge_label = RELA_TO_EDGE[rela]
                self.add_edge(cui1, cui2, rel=edge_label, source_vocab=sab)
                added += 1

        logger.info("MRREL: added %d filtered edges", added)


    def build_mock_graph(self):
        logger.info("Building expanded mock knowledge graph …")

        mock_nodes = [
            ("C0018787", "Myocardial Infarction",         "T047", "Disease", "Active Condition"),
            ("C0007222",  "Cardiovascular Disease",        "T047", "Disease", "Active Condition"),
            ("C0020538",  "Hypertension",                  "T047", "Disease", "Active Condition"),
            ("C0018801",  "Heart Failure",                 "T047", "Disease", "Active Condition"),
            ("C0003811",  "Arrhythmia",                    "T047", "Disease", "Active Condition"),
            ("C0003873",  "Atrial Fibrillation",           "T047", "Disease", "Active Condition"),
            ("C0917996",  "Coronary Artery Disease",       "T047", "Disease", "Active Condition"),
            ("C0004096",  "Asthma",                        "T047", "Disease", "Active Condition"),
            ("C0024117",  "Chronic Obstructive Pulmonary Disease", "T047", "Disease", "Active Condition"),
            ("C0032285",  "Pneumonia",                     "T047", "Disease", "Active Condition"),
            ("C0034069",  "Pulmonary Embolism",            "T047", "Disease", "Active Condition"),
            ("C0035243",  "Respiratory Failure",           "T047", "Disease", "Active Condition"),
            ("C0011849",  "Diabetes Mellitus",             "T047", "Disease", "Active Condition"),
            ("C0011854",  "Diabetes Mellitus Type 2",      "T047", "Disease", "Active Condition"),
            ("C0011860",  "Diabetes Mellitus Type 1",      "T047", "Disease", "Active Condition"),
            ("C0020676",  "Hypothyroidism",                "T047", "Disease", "Active Condition"),
            ("C0020550",  "Hyperthyroidism",               "T047", "Disease", "Active Condition"),
            ("C0029456",  "Obesity",                       "T047", "Disease", "Active Condition"),
            ("C0038454",  "Stroke",                        "T047", "Disease", "Active Condition"),
            ("C0014544",  "Epilepsy",                      "T047", "Disease", "Active Condition"),
            ("C0018193",  "Migraine",                      "T047", "Disease", "Active Condition"),
            ("C0002736",  "Alzheimer Disease",             "T047", "Disease", "Medical History"),
            ("C0030567",  "Parkinson Disease",             "T047", "Disease", "Medical History"),
            ("C0042029",  "Viral Infection",               "T047", "Disease", "Active Condition"),
            ("C0009450",  "Communicable Disease",          "T047", "Disease", "Active Condition"),
            ("C0019034",  "Hepatitis",                     "T047", "Disease", "Active Condition"),
            ("C0035243",  "Sepsis",                        "T047", "Disease", "Active Condition"),
            ("C0011644",  "Urinary Tract Infection",       "T047", "Disease", "Active Condition"),

            ("C0018681",  "Headache",                      "T184", "Symptom", "Primary Symptom"),
            ("C0015967",  "Fever",                         "T184", "Symptom", "Primary Symptom"),
            ("C0007787",  "Chest Pain",                    "T184", "Symptom", "Associated Pain"),
            ("C0013404",  "Dyspnea",                       "T184", "Symptom", "Primary Symptom"),
            ("C0004093",  "Fatigue",                       "T184", "Symptom", "Primary Symptom"),
            ("C0027497",  "Nausea",                        "T184", "Symptom", "Primary Symptom"),
            ("C0042963",  "Vomiting",                      "T184", "Symptom", "Primary Symptom"),
            ("C0012833",  "Dizziness",                     "T184", "Symptom", "Primary Symptom"),
            ("C0010200",  "Cough",                         "T184", "Symptom", "Primary Symptom"),
            ("C0039070",  "Sweating",                      "T184", "Symptom", "Primary Symptom"),
            ("C0033774",  "Pruritus",                      "T184", "Symptom", "Primary Symptom"),
            ("C0030193",  "Pain",                          "T184", "Symptom", "Associated Pain"),
            ("C0085593",  "Palpitations",                  "T184", "Symptom", "Primary Symptom"),
            ("C0042571",  "Vertigo",                       "T184", "Symptom", "Primary Symptom"),
            ("C0700184",  "Polyuria",                      "T184", "Symptom", "Primary Symptom"),
            ("C0020461",  "Polydipsia",                    "T184", "Symptom", "Primary Symptom"),
            ("C0024117",  "Wheezing",                      "T184", "Symptom", "Primary Symptom"),

            ("C0020740",  "Ibuprofen",                     "T121", "Medication", "OTC"),
            ("C0025598",  "Metformin",                     "T121", "Medication", "Prescription Drug"),
            ("C0004057",  "Aspirin",                       "T121", "Medication", "OTC"),
            ("C0699142",  "Atorvastatin",                  "T121", "Medication", "Prescription Drug"),
            ("C0939537",  "Lisinopril",                    "T121", "Medication", "Prescription Drug"),
            ("C0012265",  "Digoxin",                       "T121", "Medication", "Prescription Drug"),
            ("C0699894",  "Warfarin",                      "T121", "Medication", "Prescription Drug"),
            ("C0012862",  "Insulin",                       "T121", "Medication", "Prescription Drug"),
            ("C0041375",  "Levothyroxine",                 "T121", "Medication", "Prescription Drug"),
            ("C0003513",  "Amiodarone",                    "T121", "Medication", "Prescription Drug"),
            ("C0014442",  "Salbutamol (Albuterol)",        "T121", "Medication", "Prescription Drug"),
            ("C0008024",  "Carbamazepine",                 "T121", "Medication", "Prescription Drug"),
            ("C0025219",  "Metoprolol",                    "T121", "Medication", "Prescription Drug"),
            ("C0002800",  "Amlodipine",                    "T121", "Medication", "Prescription Drug"),
            ("C0030827",  "Penicillin",                    "T121", "Medication", "Prescription Drug"),
            ("C0699428",  "Ciprofloxacin",                 "T121", "Medication", "Prescription Drug"),
            ("C0699630",  "Omeprazole",                    "T121", "Medication", "Prescription Drug"),
            ("C0004147",  "Atorvastatin",                  "T200", "Medication", "Prescription Drug"),

            ("C0013516",  "Electrocardiogram (ECG)",       "T060", "Procedure", "Diagnostic Test"),
            ("C0009566",  "Coronary Angiography",          "T060", "Procedure", "Diagnostic Test"),
            ("C0018761",  "Cardiac Catheterization",       "T061", "Procedure", "Therapeutic Surgery"),
            ("C0024485",  "MRI Brain",                     "T060", "Procedure", "Diagnostic Test"),
            ("C0040945",  "CT Scan",                       "T060", "Procedure", "Diagnostic Test"),
            ("C0009403",  "Complete Blood Count",          "T060", "Procedure", "Diagnostic Test"),
            ("C0430169",  "HbA1c Test",                    "T060", "Procedure", "Diagnostic Test"),
            ("C0034642",  "Pulmonary Function Test",       "T060", "Procedure", "Diagnostic Test"),
            ("C0034245",  "Spirometry",                    "T060", "Procedure", "Diagnostic Test"),
            ("C0042048",  "Urinalysis",                    "T060", "Procedure", "Diagnostic Test"),
            ("C0018760",  "Coronary Artery Bypass Graft",  "T061", "Procedure", "Therapeutic Surgery"),
            ("C0040771",  "Thyroid Function Test",         "T060", "Procedure", "Diagnostic Test"),

            ("C0199176",  "Blood Pressure Monitoring",     "T058", "HealthCareActivity", "N/A"),
            ("C0017665",  "Blood Glucose Monitoring",      "T058", "HealthCareActivity", "N/A"),
            ("C0199176",  "Cardiac Rehabilitation",        "T058", "HealthCareActivity", "N/A"),
            ("C0033325",  "Physical Therapy",              "T058", "HealthCareActivity", "N/A"),
        ]

        mock_edges = [
            ("C0007787", "C0018787", "manifestation_of"),
            ("C0013404", "C0018787", "manifestation_of"),
            ("C0085593", "C0003873", "manifestation_of"),
            ("C0085593", "C0003811", "manifestation_of"),
            ("C0013404", "C0018801", "manifestation_of"),
            ("C0004093", "C0018801", "manifestation_of"),
            ("C0018787", "C0018801", "causes"),
            ("C0020538", "C0018787", "causes"),
            ("C0020538", "C0018801", "causes"),
            ("C0020538", "C0038454", "causes"),
            ("C0917996", "C0018787", "causes"),
            ("C0003873", "C0038454", "causes"),
            ("C0004057", "C0018787", "treats"),
            ("C0004057", "C0917996", "treats"),
            ("C0699142", "C0917996", "treats"),
            ("C0699142", "C0020538", "treats"),
            ("C0939537", "C0020538", "treats"),
            ("C0939537", "C0018801", "treats"),
            ("C0025219", "C0020538", "treats"),
            ("C0025219", "C0003873", "treats"),
            ("C0002800", "C0020538", "treats"),
            ("C0699894", "C0003873", "treats"),
            ("C0012265", "C0018801", "treats"),
            ("C0003513", "C0003873", "treats"),
            ("C0013516", "C0018787", "treats"),
            ("C0013516", "C0003873", "treats"),
            ("C0009566", "C0917996", "treats"),
            ("C0018761", "C0917996", "treats"),
            ("C0018760", "C0917996", "treats"),
            ("C0699894", "C0004057", "contraindicates"),
            ("C0003513", "C0012265", "contraindicates"),

            ("C0010200", "C0004096", "manifestation_of"),
            ("C0013404", "C0004096", "manifestation_of"),
            ("C0010200", "C0024117", "manifestation_of"),
            ("C0013404", "C0024117", "manifestation_of"),
            ("C0013404", "C0034069", "manifestation_of"),
            ("C0007787", "C0034069", "manifestation_of"),
            ("C0004096", "C0035243", "causes"),
            ("C0024117", "C0035243", "causes"),
            ("C0014442", "C0004096", "treats"),
            ("C0034642", "C0004096", "treats"),
            ("C0034642", "C0024117", "treats"),
            ("C0034245", "C0024117", "treats"),
            ("C0040945", "C0034069", "treats"),

            ("C0700184", "C0011854", "manifestation_of"),
            ("C0020461", "C0011854", "manifestation_of"),
            ("C0700184", "C0011860", "manifestation_of"),
            ("C0004093", "C0020676", "manifestation_of"),
            ("C0029456", "C0011854", "causes"),
            ("C0029456", "C0020538", "causes"),
            ("C0025598", "C0011854", "treats"),
            ("C0012862", "C0011860", "treats"),
            ("C0012862", "C0011854", "treats"),
            ("C0041375", "C0020676", "treats"),
            ("C0430169", "C0011854", "treats"),
            ("C0017665", "C0011854", "treats"),

            ("C0018681", "C0018193", "manifestation_of"),
            ("C0012833", "C0018193", "manifestation_of"),
            ("C0012833", "C0038454", "manifestation_of"),
            ("C0042571", "C0038454", "manifestation_of"),
            ("C0020740", "C0018193", "treats"),
            ("C0020740", "C0018681", "treats"),
            ("C0008024", "C0014544", "treats"),
            ("C0024485", "C0038454", "treats"),
            ("C0024485", "C0002736", "treats"),
            ("C0040945", "C0038454", "treats"),
            ("C0038454", "C0018681", "causes"),
            ("C0038454", "C0012833", "causes"),

            ("C0015967", "C0042029", "manifestation_of"),
            ("C0018681", "C0042029", "manifestation_of"),
            ("C0027497", "C0042029", "manifestation_of"),
            ("C0015967", "C0032285", "manifestation_of"),
            ("C0010200", "C0032285", "manifestation_of"),
            ("C0015967", "C0019034", "manifestation_of"),
            ("C0015967", "C0011644", "manifestation_of"),
            ("C0020740", "C0015967", "treats"),
            ("C0020740", "C0042029", "treats"),
            ("C0030827", "C0032285", "treats"),
            ("C0699428", "C0011644", "treats"),
            ("C0699428", "C0032285", "treats"),
            ("C0042048", "C0011644", "treats"),
            ("C0009403", "C0032285", "treats"),
            ("C0032285", "C0035243", "causes"),

            ("C0012862", "C0025598", "contraindicates"),
            ("C0008024", "C0003513", "contraindicates"),
        ]

        for cui, name, tui, l1, l2 in mock_nodes:
            self.add_node(cui, name, tui, l1, l2, sources=["MOCK"])

        for src, tgt, rel in mock_edges:
            self.add_edge(src, tgt, rel=rel, source_vocab="MOCK", confidence=1.0)

        logger.info(
            "Mock graph: %d nodes, %d edges",
            self.G.number_of_nodes(),
            self.G.number_of_edges(),
        )


    def save(self, output_dir: Path = OUTPUT_DIR):
        output_dir.mkdir(parents=True, exist_ok=True)

        graph_path = output_dir / "knowledge_graph.gpickle"
        with open(graph_path, "wb") as f:
            pickle.dump(self.G, f)
        logger.info("Graph saved: %s  (%d nodes, %d edges)",
                    graph_path, self.G.number_of_nodes(), self.G.number_of_edges())

        nodes_path = output_dir / "knowledge_graph_nodes.csv"
        node_rows = [
            {"cui": n, **d}
            for n, d in self.G.nodes(data=True)
        ]
        pd.DataFrame(node_rows).to_csv(nodes_path, index=False)
        logger.info("Node manifest: %s", nodes_path)

        edges_path = output_dir / "knowledge_graph_edges.csv"
        edge_rows = [
            {"src": u, "tgt": v, **d}
            for u, v, d in self.G.edges(data=True)
        ]
        pd.DataFrame(edge_rows).to_csv(edges_path, index=False)
        logger.info("Edge manifest: %s", edges_path)

    @staticmethod
    def load(output_dir: Path = OUTPUT_DIR) -> nx.DiGraph:
        graph_path = output_dir / "knowledge_graph.gpickle"
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
        logger.info("Graph loaded: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        return G


    def print_stats(self):
        G = self.G
        print("\n── Knowledge Graph Stats ──────────────────────────────")
        print(f"  Nodes : {G.number_of_nodes()}")
        print(f"  Edges : {G.number_of_edges()}")
        by_type = {}
        for _, d in G.nodes(data=True):
            by_type[d["type_l1"]] = by_type.get(d["type_l1"], 0) + 1
        for t, cnt in sorted(by_type.items()):
            print(f"    {t:<22} {cnt} nodes")
        by_rel = {}
        for _, _, d in G.edges(data=True):
            by_rel[d["rel"]] = by_rel.get(d["rel"], 0) + 1
        for r, cnt in sorted(by_rel.items()):
            print(f"    {r:<22} {cnt} edges")
        print("────────────────────────────────────────────────────────\n")



def main():
    parser = argparse.ArgumentParser(description="Phase 3 — Build UMLS Knowledge Graph")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock data (no UMLS licence required)")
    parser.add_argument("--mrconso", type=str, default="MRCONSO.RRF",
                        help="Path to MRCONSO.RRF (UMLS Metathesaurus)")
    parser.add_argument("--mrsty", type=str, default="MRSTY.RRF",
                        help="Path to MRSTY.RRF (Semantic Types)")
    parser.add_argument("--mrrel", type=str, default="MRREL.RRF",
                        help="Path to MRREL.RRF (Relationships)")
    parser.add_argument("--out", type=str, default=str(OUTPUT_DIR),
                        help="Output directory for graph files")
    args = parser.parse_args()

    builder = KnowledgeGraphBuilder()

    if args.mock:
        builder.build_mock_graph()
    else:
        builder.load_mrconso(args.mrconso)
        builder.load_mrsty(args.mrsty)
        builder.load_mrrel(args.mrrel)

    builder.print_stats()
    builder.save(Path(args.out))


if __name__ == "__main__":
    main()
