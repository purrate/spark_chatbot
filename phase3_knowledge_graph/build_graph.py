"""
build_graph.py  — Phase 3: Knowledge Graph
-------------------------------------------
Parses UMLS Metathesaurus .RRF files and builds a NetworkX knowledge graph
filtered to the 4 clinical edge types defined in the Phase 0 ontology schema.

Two modes:
  1. UMLS mode (production):
       python build_graph.py --mrconso MRCONSO.RRF --mrrel MRREL.RRF
  2. Mock mode (dev / no UMLS licence):
       python build_graph.py --mock

Outputs:
  phase3_knowledge_graph/
      knowledge_graph.gpickle   — serialised NetworkX DiGraph
      knowledge_graph_nodes.csv — node manifest for inspection
      knowledge_graph_edges.csv — edge manifest for inspection

Dependencies:
    pip install networkx pandas tqdm
"""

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

# ─── Constants (from Phase 0 ontology schema) ─────────────────────────────────

# UMLS Semantic Type → coarse L1 label map
TUI_TO_L1: Dict[str, str] = {
    "T047": "Disease",
    "T184": "Symptom",
    "T121": "Medication",
    "T200": "Medication",
    "T060": "Procedure",
    "T061": "Procedure",
    "T058": "HealthCareActivity",
}

# Fine-grained L2 sub-types per L1 (first value used as default)
L1_TO_L2_DEFAULTS: Dict[str, str] = {
    "Disease":            "Active Condition",
    "Symptom":            "Primary Symptom",
    "Medication":         "Prescription Drug",
    "Procedure":          "Diagnostic Test",
    "HealthCareActivity": "N/A",
}

# UMLS RELA values that map to our 4 allowed edge labels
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


# ─── Graph builder ────────────────────────────────────────────────────────────

class KnowledgeGraphBuilder:
    """
    Builds a directed NetworkX knowledge graph from UMLS .RRF files
    (or a small mock dataset for offline development).
    """

    def __init__(self):
        self.G: nx.DiGraph = nx.DiGraph()

    # ── Node management ────────────────────────────────────────────────────

    def add_node(
        self,
        cui: str,
        name: str,
        tui: str,
        type_l1: str,
        type_l2: Optional[str] = None,
        sources: Optional[List[str]] = None,
    ):
        """Upsert a node with UMLS metadata."""
        if cui in self.G:
            # merge sources list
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
        """Add a directed edge if both nodes exist and rel is allowed."""
        if src_cui not in self.G or tgt_cui not in self.G:
            return   # dangling edge — skip
        if self.G.has_edge(src_cui, tgt_cui):
            return   # deduplicate
        self.G.add_edge(
            src_cui,
            tgt_cui,
            rel=rel,
            source_vocab=source_vocab,
            confidence=confidence,
        )

    # ── UMLS .RRF parsers ──────────────────────────────────────────────────

    def load_mrconso(self, mrconso_path: str, language: str = "ENG"):
        """
        Parse MRCONSO.RRF to extract concept preferred names.

        MRCONSO columns (pipe-delimited):
          0:CUI 1:LAT 2:TS 3:LUI 4:STT 5:SUI 6:ISPREF 7:AUI
          8:SAUI 9:SCUI 10:SDUI 11:SAB 12:TTY 13:CODE 14:STR
          15:SRL 16:SUPPRESS 17:CVF

        We keep only English, preferred (TS=P, STT=PF, ISPREF=Y) terms.
        """
        logger.info("Parsing MRCONSO.RRF …")
        kept = 0
        with open(mrconso_path, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("|")
                if len(cols) < 15:
                    continue
                cui  = cols[0]
                lat  = cols[1]
                ts   = cols[2]     # P = preferred
                stt  = cols[4]     # PF = preferred form
                ispref = cols[6]   # Y = preferred
                sab  = cols[11]    # source vocabulary
                name = cols[14]

                if lat != language:
                    continue
                if ts != "P" or stt != "PF" or ispref != "Y":
                    continue

                # Placeholder: TUI resolved via MRSTY; store empty for now
                self.add_node(cui, name, tui="", type_l1="Unknown", sources=[sab])
                kept += 1

        logger.info("MRCONSO: kept %d preferred English concepts", kept)

    def load_mrsty(self, mrsty_path: str):
        """
        Parse MRSTY.RRF to attach TUIs + L1 labels to nodes.

        MRSTY columns: CUI | TUI | STN | STY | ATUI | CVF
        """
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
                # Only overwrite if node still unclassified
                if self.G.nodes[cui]["type_l1"] == "Unknown":
                    l1 = TUI_TO_L1[tui]
                    self.G.nodes[cui]["tui"]    = tui
                    self.G.nodes[cui]["type_l1"] = l1
                    self.G.nodes[cui]["type_l2"] = L1_TO_L2_DEFAULTS[l1]
                    updated += 1

        # Remove nodes that are not in our 4 clinical categories
        before = self.G.number_of_nodes()
        to_remove = [n for n, d in self.G.nodes(data=True) if d["type_l1"] == "Unknown"]
        self.G.remove_nodes_from(to_remove)
        logger.info(
            "MRSTY: typed %d nodes | pruned %d non-clinical | remaining %d",
            updated, len(to_remove), self.G.number_of_nodes()
        )

    def load_mrrel(self, mrrel_path: str):
        """
        Parse MRREL.RRF to add edges.

        MRREL columns:
          0:CUI1 1:AUI1 2:STYPE1 3:REL 4:CUI2 5:AUI2
          6:STYPE2 7:RELA 8:RUI 9:SRUI 10:SAB 11:SL
          12:RG 13:DIR 14:SUPPRESS 15:CVF
        """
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

    # ── Mock mode (no UMLS licence needed) ────────────────────────────────

    def build_mock_graph(self):
        """
        Large clinical mock graph spanning 60+ UMLS concepts across 5 entity types
        and 5 clinical domains: Cardiology, Pulmonology, Endocrinology,
        Neurology, and Infectious Disease.
        """
        logger.info("Building expanded mock knowledge graph …")

        # ── FORMAT: (CUI, Canonical Name, TUI, L1, L2) ──────────────────────
        mock_nodes = [
            # ── DISEASES ─────────────────────────────────────────────────────
            # Cardiovascular
            ("C0018787", "Myocardial Infarction",         "T047", "Disease", "Active Condition"),
            ("C0007222",  "Cardiovascular Disease",        "T047", "Disease", "Active Condition"),
            ("C0020538",  "Hypertension",                  "T047", "Disease", "Active Condition"),
            ("C0018801",  "Heart Failure",                 "T047", "Disease", "Active Condition"),
            ("C0003811",  "Arrhythmia",                    "T047", "Disease", "Active Condition"),
            ("C0003873",  "Atrial Fibrillation",           "T047", "Disease", "Active Condition"),
            ("C0917996",  "Coronary Artery Disease",       "T047", "Disease", "Active Condition"),
            # Pulmonary
            ("C0004096",  "Asthma",                        "T047", "Disease", "Active Condition"),
            ("C0024117",  "Chronic Obstructive Pulmonary Disease", "T047", "Disease", "Active Condition"),
            ("C0032285",  "Pneumonia",                     "T047", "Disease", "Active Condition"),
            ("C0034069",  "Pulmonary Embolism",            "T047", "Disease", "Active Condition"),
            ("C0035243",  "Respiratory Failure",           "T047", "Disease", "Active Condition"),
            # Endocrine
            ("C0011849",  "Diabetes Mellitus",             "T047", "Disease", "Active Condition"),
            ("C0011854",  "Diabetes Mellitus Type 2",      "T047", "Disease", "Active Condition"),
            ("C0011860",  "Diabetes Mellitus Type 1",      "T047", "Disease", "Active Condition"),
            ("C0020676",  "Hypothyroidism",                "T047", "Disease", "Active Condition"),
            ("C0020550",  "Hyperthyroidism",               "T047", "Disease", "Active Condition"),
            ("C0029456",  "Obesity",                       "T047", "Disease", "Active Condition"),
            # Neurological
            ("C0038454",  "Stroke",                        "T047", "Disease", "Active Condition"),
            ("C0014544",  "Epilepsy",                      "T047", "Disease", "Active Condition"),
            ("C0018193",  "Migraine",                      "T047", "Disease", "Active Condition"),
            ("C0002736",  "Alzheimer Disease",             "T047", "Disease", "Medical History"),
            ("C0030567",  "Parkinson Disease",             "T047", "Disease", "Medical History"),
            # Infectious
            ("C0042029",  "Viral Infection",               "T047", "Disease", "Active Condition"),
            ("C0009450",  "Communicable Disease",          "T047", "Disease", "Active Condition"),
            ("C0019034",  "Hepatitis",                     "T047", "Disease", "Active Condition"),
            ("C0035243",  "Sepsis",                        "T047", "Disease", "Active Condition"),
            ("C0011644",  "Urinary Tract Infection",       "T047", "Disease", "Active Condition"),

            # ── SYMPTOMS ─────────────────────────────────────────────────────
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

            # ── MEDICATIONS ──────────────────────────────────────────────────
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

            # ── PROCEDURES ───────────────────────────────────────────────────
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

            # ── HEALTH CARE ACTIVITIES ───────────────────────────────────────
            ("C0199176",  "Blood Pressure Monitoring",     "T058", "HealthCareActivity", "N/A"),
            ("C0017665",  "Blood Glucose Monitoring",      "T058", "HealthCareActivity", "N/A"),
            ("C0199176",  "Cardiac Rehabilitation",        "T058", "HealthCareActivity", "N/A"),
            ("C0033325",  "Physical Therapy",              "T058", "HealthCareActivity", "N/A"),

            # ── MISSING FROM TRAINING DATA — DISEASES ─────────────────────────
            ("C0006277",  "Bronchitis",                     "T047", "Disease", "Active Condition"),
            ("C0011570",  "Depression",                     "T047", "Disease", "Active Condition"),
            ("C0003467",  "Anxiety Disorder",               "T047", "Disease", "Active Condition"),
            ("C0013595",  "Eczema",                         "T047", "Disease", "Active Condition"),
            ("C0017168",  "GERD",                           "T047", "Disease", "Active Condition"),
            ("C0003864",  "Arthritis",                      "T047", "Disease", "Active Condition"),
            ("C0029461",  "Osteoporosis",                   "T047", "Disease", "Active Condition"),
            ("C0001883",  "Allergic Rhinitis",              "T047", "Disease", "Active Condition"),
            ("C0018681",  "Insomnia",                       "T047", "Disease", "Active Condition"),
            ("C0002871",  "Anemia",                         "T047", "Disease", "Active Condition"),
            ("C0020473",  "High Cholesterol",               "T047", "Disease", "Active Condition"),
            ("C0001339",  "Acne",                           "T047", "Disease", "Active Condition"),
            ("C0017601",  "Glaucoma",                       "T047", "Disease", "Active Condition"),
            ("C0018099",  "Gout",                           "T047", "Disease", "Active Condition"),
            ("C0015672",  "Food Poisoning",                 "T047", "Disease", "Active Condition"),
            ("C0038436",  "Strep Throat",                   "T047", "Disease", "Active Condition"),
            ("C0014356",  "ADHD",                           "T047", "Disease", "Active Condition"),

            # ── MISSING FROM TRAINING DATA — SYMPTOMS ─────────────────────────
            ("C0003862",  "Joint Pain",                     "T184", "Symptom", "Associated Pain"),
            ("C0344232",  "Blurred Vision",                 "T184", "Symptom", "Primary Symptom"),
            ("C0018834",  "Heartburn",                      "T184", "Symptom", "Primary Symptom"),
            ("C0850149",  "Dry Cough",                      "T184", "Symptom", "Primary Symptom"),
            ("C0037763",  "Sore Throat",                    "T184", "Symptom", "Primary Symptom"),
            ("C0030252",  "Palpitations",                   "T184", "Symptom", "Primary Symptom"),
            ("C0015230",  "Skin Rash",                      "T184", "Symptom", "Primary Symptom"),
            ("C0231218",  "Weakness",                       "T184", "Symptom", "Primary Symptom"),
            ("C0085631",  "Sleeplessness",                  "T184", "Symptom", "Primary Symptom"),
            ("C0085632",  "Sneezing",                       "T184", "Symptom", "Primary Symptom"),
            ("C0030554",  "Back Pain",                      "T184", "Symptom", "Associated Pain"),

            # ── MISSING FROM TRAINING DATA — MEDICATIONS ──────────────────────
            ("C0074393",  "Sertraline",                     "T121", "Medication", "Prescription Drug"),
            ("C0002310",  "Alprazolam",                     "T121", "Medication", "Prescription Drug"),
            ("C0038806",  "Sumatriptan",                    "T121", "Medication", "Prescription Drug"),
            ("C0020268",  "Hydrocortisone",                 "T121", "Medication", "Prescription Drug"),
            ("C0028978",  "Omeprazole",                     "T121", "Medication", "Prescription Drug"),
            ("C0000970",  "Acetaminophen",                  "T121", "Medication", "OTC"),
            ("C0002645",  "Amoxicillin",                    "T121", "Medication", "Prescription Drug"),
            ("C0025787",  "Melatonin",                      "T121", "Medication", "OTC"),
            ("C0699658",  "Alendronate",                    "T121", "Medication", "Prescription Drug"),
            ("C0699655",  "Loratadine",                     "T121", "Medication", "OTC"),
            ("C0064490",  "Iron Supplements",               "T121", "Medication", "OTC"),
            ("C0699645",  "Atorvastatin",                   "T121", "Medication", "Prescription Drug"),
            ("C0005135",  "Benzoyl Peroxide",               "T121", "Medication", "OTC"),
            ("C0282095",  "Latanoprost",                    "T121", "Medication", "Prescription Drug"),
            ("C0699660",  "Allopurinol",                    "T121", "Medication", "Prescription Drug"),
            ("C0699188",  "Bismuth Subsalicylate",          "T121", "Medication", "OTC"),
            ("C0001617",  "Adderall",                       "T121", "Medication", "Prescription Drug"),
            ("C0040805",  "Tiotropium",                     "T121", "Medication", "Prescription Drug"),
        ]

        # ── FORMAT: (src_CUI, tgt_CUI, edge_label) ───────────────────────────
        mock_edges = [
            # ── Cardiovascular ───────────────────────────────────────────────
            ("C0007787", "C0018787", "manifestation_of"),   # Chest Pain → MI
            ("C0013404", "C0018787", "manifestation_of"),   # Dyspnea → MI
            ("C0085593", "C0003873", "manifestation_of"),   # Palpitations → AFib
            ("C0085593", "C0003811", "manifestation_of"),   # Palpitations → Arrhythmia
            ("C0013404", "C0018801", "manifestation_of"),   # Dyspnea → Heart Failure
            ("C0004093", "C0018801", "manifestation_of"),   # Fatigue → Heart Failure
            ("C0018787", "C0018801", "causes"),             # MI causes Heart Failure
            ("C0020538", "C0018787", "causes"),             # Hypertension causes MI
            ("C0020538", "C0018801", "causes"),             # Hypertension causes HF
            ("C0020538", "C0038454", "causes"),             # Hypertension causes Stroke
            ("C0917996", "C0018787", "causes"),             # CAD causes MI
            ("C0003873", "C0038454", "causes"),             # AFib causes Stroke
            ("C0004057", "C0018787", "treats"),             # Aspirin treats MI
            ("C0004057", "C0917996", "treats"),             # Aspirin treats CAD
            ("C0699142", "C0917996", "treats"),             # Atorvastatin treats CAD
            ("C0699142", "C0020538", "treats"),             # Atorvastatin treats HTN
            ("C0939537", "C0020538", "treats"),             # Lisinopril treats HTN
            ("C0939537", "C0018801", "treats"),             # Lisinopril treats HF
            ("C0025219", "C0020538", "treats"),             # Metoprolol treats HTN
            ("C0025219", "C0003873", "treats"),             # Metoprolol treats AFib
            ("C0002800", "C0020538", "treats"),             # Amlodipine treats HTN
            ("C0699894", "C0003873", "treats"),             # Warfarin treats AFib
            ("C0012265", "C0018801", "treats"),             # Digoxin treats HF
            ("C0003513", "C0003873", "treats"),             # Amiodarone treats AFib
            ("C0013516", "C0018787", "treats"),             # ECG diagnoses MI
            ("C0013516", "C0003873", "treats"),             # ECG diagnoses AFib
            ("C0009566", "C0917996", "treats"),             # Angiography diagnoses CAD
            ("C0018761", "C0917996", "treats"),             # Catheterization treats CAD
            ("C0018760", "C0917996", "treats"),             # CABG treats CAD
            ("C0699894", "C0004057", "contraindicates"),   # Warfarin contraindicates Aspirin
            ("C0003513", "C0012265", "contraindicates"),   # Amiodarone contraindicates Digoxin

            # ── Pulmonary ────────────────────────────────────────────────────
            ("C0010200", "C0004096", "manifestation_of"),   # Cough → Asthma
            ("C0013404", "C0004096", "manifestation_of"),   # Dyspnea → Asthma
            ("C0010200", "C0024117", "manifestation_of"),   # Cough → COPD
            ("C0013404", "C0024117", "manifestation_of"),   # Dyspnea → COPD
            ("C0013404", "C0034069", "manifestation_of"),   # Dyspnea → PE
            ("C0007787", "C0034069", "manifestation_of"),   # Chest Pain → PE
            ("C0004096", "C0035243", "causes"),             # Asthma causes Resp Failure
            ("C0024117", "C0035243", "causes"),             # COPD causes Resp Failure
            ("C0014442", "C0004096", "treats"),             # Albuterol treats Asthma
            ("C0034642", "C0004096", "treats"),             # PFT diagnoses Asthma
            ("C0034642", "C0024117", "treats"),             # PFT diagnoses COPD
            ("C0034245", "C0024117", "treats"),             # Spirometry diagnoses COPD
            ("C0040945", "C0034069", "treats"),             # CT diagnoses PE

            # ── Endocrine ────────────────────────────────────────────────────
            ("C0700184", "C0011854", "manifestation_of"),   # Polyuria → T2DM
            ("C0020461", "C0011854", "manifestation_of"),   # Polydipsia → T2DM
            ("C0700184", "C0011860", "manifestation_of"),   # Polyuria → T1DM
            ("C0004093", "C0020676", "manifestation_of"),   # Fatigue → Hypothyroidism
            ("C0029456", "C0011854", "causes"),             # Obesity causes T2DM
            ("C0029456", "C0020538", "causes"),             # Obesity causes Hypertension
            ("C0025598", "C0011854", "treats"),             # Metformin treats T2DM
            ("C0012862", "C0011860", "treats"),             # Insulin treats T1DM
            ("C0012862", "C0011854", "treats"),             # Insulin treats T2DM
            ("C0041375", "C0020676", "treats"),             # Levothyroxine treats Hypothyroidism
            ("C0430169", "C0011854", "treats"),             # HbA1c monitors T2DM
            ("C0017665", "C0011854", "treats"),             # Glucose monitoring for T2DM

            # ── Neurological ─────────────────────────────────────────────────
            ("C0018681", "C0018193", "manifestation_of"),   # Headache → Migraine
            ("C0012833", "C0018193", "manifestation_of"),   # Dizziness → Migraine
            ("C0012833", "C0038454", "manifestation_of"),   # Dizziness → Stroke
            ("C0042571", "C0038454", "manifestation_of"),   # Vertigo → Stroke
            ("C0020740", "C0018193", "treats"),             # Ibuprofen treats Migraine
            ("C0020740", "C0018681", "treats"),             # Ibuprofen treats Headache
            ("C0008024", "C0014544", "treats"),             # Carbamazepine treats Epilepsy
            ("C0024485", "C0038454", "treats"),             # MRI diagnoses Stroke
            ("C0024485", "C0002736", "treats"),             # MRI diagnoses Alzheimer
            ("C0040945", "C0038454", "treats"),             # CT diagnoses Stroke
            ("C0038454", "C0018681", "causes"),             # Stroke causes Headache
            ("C0038454", "C0012833", "causes"),             # Stroke causes Dizziness

            # ── Infectious Disease ───────────────────────────────────────────
            ("C0015967", "C0042029", "manifestation_of"),   # Fever → Viral Infection
            ("C0018681", "C0042029", "manifestation_of"),   # Headache → Viral Infection
            ("C0027497", "C0042029", "manifestation_of"),   # Nausea → Viral Infection
            ("C0015967", "C0032285", "manifestation_of"),   # Fever → Pneumonia
            ("C0010200", "C0032285", "manifestation_of"),   # Cough → Pneumonia
            ("C0015967", "C0019034", "manifestation_of"),   # Fever → Hepatitis
            ("C0015967", "C0011644", "manifestation_of"),   # Fever → UTI
            ("C0020740", "C0015967", "treats"),             # Ibuprofen treats Fever
            ("C0020740", "C0042029", "treats"),             # Ibuprofen treats Viral Infection
            ("C0030827", "C0032285", "treats"),             # Penicillin treats Pneumonia
            ("C0699428", "C0011644", "treats"),             # Ciprofloxacin treats UTI
            ("C0699428", "C0032285", "treats"),             # Ciprofloxacin treats Pneumonia
            ("C0042048", "C0011644", "treats"),             # Urinalysis diagnoses UTI
            ("C0009403", "C0032285", "treats"),             # CBC diagnoses Pneumonia
            ("C0032285", "C0035243", "causes"),             # Pneumonia causes Sepsis

            # ── Drug-drug contraindicates ────────────────────────────────────
            ("C0012862", "C0025598", "contraindicates"),   # Insulin contraindicates Metformin (overlap risk)
            ("C0008024", "C0003513", "contraindicates"),   # Carbamazepine contraindicates Amiodarone

            # ── Psychiatry / Mental Health ─────────────────────────────────────
            ("C0004093", "C0011570", "manifestation_of"),   # Fatigue → Depression
            ("C0085631", "C0011570", "manifestation_of"),   # Sleeplessness → Depression
            ("C0030252", "C0003467", "manifestation_of"),   # Palpitations → Anxiety
            ("C0039070", "C0003467", "manifestation_of"),   # Sweating → Anxiety
            ("C0074393", "C0011570", "treats"),             # Sertraline treats Depression
            ("C0002310", "C0003467", "treats"),             # Alprazolam treats Anxiety
            ("C0011570", "C0004093", "causes"),             # Depression causes Fatigue

            # ── Dermatology ────────────────────────────────────────────────────
            ("C0033774", "C0013595", "manifestation_of"),   # Pruritus → Eczema
            ("C0015230", "C0013595", "manifestation_of"),   # Skin Rash → Eczema
            ("C0020268", "C0013595", "treats"),             # Hydrocortisone treats Eczema
            ("C0005135", "C0001339", "treats"),             # Benzoyl Peroxide treats Acne

            # ── Gastroenterology ───────────────────────────────────────────────
            ("C0018834", "C0017168", "manifestation_of"),   # Heartburn → GERD
            ("C0027497", "C0017168", "manifestation_of"),   # Nausea → GERD
            ("C0028978", "C0017168", "treats"),             # Omeprazole treats GERD
            ("C0042963", "C0015672", "manifestation_of"),   # Vomiting → Food Poisoning
            ("C0699188", "C0015672", "treats"),             # Bismuth Subsalicylate treats Food Poisoning

            # ── Musculoskeletal ────────────────────────────────────────────────
            ("C0003862", "C0003864", "manifestation_of"),   # Joint Pain → Arthritis
            ("C0020740", "C0003864", "treats"),             # Ibuprofen treats Arthritis
            ("C0030554", "C0029461", "manifestation_of"),   # Back Pain → Osteoporosis
            ("C0699658", "C0029461", "treats"),             # Alendronate treats Osteoporosis
            ("C0699660", "C0018099", "treats"),             # Allopurinol treats Gout

            # ── Respiratory (extended) ─────────────────────────────────────────
            ("C0010200", "C0006277", "manifestation_of"),   # Cough → Bronchitis
            ("C0037763", "C0006277", "manifestation_of"),   # Sore Throat → Bronchitis
            ("C0002645", "C0006277", "treats"),             # Amoxicillin treats Bronchitis
            ("C0002645", "C0032285", "treats"),             # Amoxicillin treats Pneumonia
            ("C0040805", "C0024117", "treats"),             # Tiotropium treats COPD
            ("C0085632", "C0001883", "manifestation_of"),   # Sneezing → Allergic Rhinitis
            ("C0699655", "C0001883", "treats"),             # Loratadine treats Allergic Rhinitis
            ("C0037763", "C0038436", "manifestation_of"),   # Sore Throat → Strep Throat
            ("C0030827", "C0038436", "treats"),             # Penicillin treats Strep Throat

            # ── Neurology (extended) / Migraine ────────────────────────────────
            ("C0038806", "C0018193", "treats"),             # Sumatriptan treats Migraine
            ("C0000970", "C0018681", "treats"),             # Acetaminophen treats Headache
            ("C0000970", "C0015967", "treats"),             # Acetaminophen treats Fever
            ("C0001617", "C0014356", "treats"),             # Adderall treats ADHD

            # ── Other ─────────────────────────────────────────────────────────
            ("C0231218", "C0002871", "manifestation_of"),   # Weakness → Anemia
            ("C0064490", "C0002871", "treats"),             # Iron Supplements treats Anemia
            ("C0085631", "C0018681", "manifestation_of"),   # Sleeplessness → Insomnia
            ("C0025787", "C0018681", "treats"),             # Melatonin treats Insomnia
            ("C0282095", "C0017601", "treats"),             # Latanoprost treats Glaucoma
            ("C0344232", "C0017601", "manifestation_of"),   # Blurred Vision → Glaucoma
            ("C0344232", "C0011854", "manifestation_of"),   # Blurred Vision → T2DM
            ("C0699645", "C0020473", "treats"),             # Atorvastatin treats High Cholesterol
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

    # ── Serialisation ──────────────────────────────────────────────────────

    def save(self, output_dir: Path = OUTPUT_DIR):
        """Save graph to .gpickle + CSV manifests for inspection."""
        output_dir.mkdir(parents=True, exist_ok=True)

        graph_path = output_dir / "knowledge_graph.gpickle"
        with open(graph_path, "wb") as f:
            pickle.dump(self.G, f)
        logger.info("Graph saved: %s  (%d nodes, %d edges)",
                    graph_path, self.G.number_of_nodes(), self.G.number_of_edges())

        # Node CSV
        nodes_path = output_dir / "knowledge_graph_nodes.csv"
        node_rows = [
            {"cui": n, **d}
            for n, d in self.G.nodes(data=True)
        ]
        pd.DataFrame(node_rows).to_csv(nodes_path, index=False)
        logger.info("Node manifest: %s", nodes_path)

        # Edge CSV
        edges_path = output_dir / "knowledge_graph_edges.csv"
        edge_rows = [
            {"src": u, "tgt": v, **d}
            for u, v, d in self.G.edges(data=True)
        ]
        pd.DataFrame(edge_rows).to_csv(edges_path, index=False)
        logger.info("Edge manifest: %s", edges_path)

    @staticmethod
    def load(output_dir: Path = OUTPUT_DIR) -> nx.DiGraph:
        """Load a previously saved graph from disk."""
        graph_path = output_dir / "knowledge_graph.gpickle"
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
        logger.info("Graph loaded: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        return G

    # ── Quick stats ────────────────────────────────────────────────────────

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


# ─── CLI entry-point ──────────────────────────────────────────────────────────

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
