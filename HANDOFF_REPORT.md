# Autonomous Medical Chatbot — Handoff Report
## For: Phase 3 (Knowledge Graph) Developer

---

## Project Overview

This project is an **Autonomous Medical Chatbot** that extracts clinical entities from patient-doctor conversations, maps them to UMLS (Unified Medical Language System) concepts, and uses a Graph + Chain of Thought LLM pipeline to answer medical questions intelligently.

The architecture spans 6 phases. **Phases 0, 1, and 2 are complete.** This report explains exactly what was built and what outputs Phase 3 should consume.

---

## Completed Work (Your Context)

### Phase 0: Ontology & Schema Design ✅

We defined a strict two-level entity taxonomy. **Your Knowledge Graph must model these exact entity types as nodes:**

#### Level 1 (Coarse UMLS Categories)
| Label Code | Entity Type       | UMLS Semantic Type (TUI) |
|------------|-------------------|--------------------------|
| `DIS`      | Disease           | `T047`                   |
| `SYM`      | Symptom           | `T184`                   |
| `MED`      | Medication        | `T121`, `T200`           |
| `PRO`      | Procedure         | `T060`, `T061`           |
| `HCA`      | Health Care Activity | `T058`              |

#### Level 2 (Fine-Grained Sub-types, node properties in the graph)
| L1 Entity  | L2 Sub-types                                          |
|------------|-------------------------------------------------------|
| Disease    | `Active Condition`, `Medical History`, `Pathologic Function` |
| Symptom    | `Primary Symptom`, `Associated Pain`                  |
| Medication | `Prescription Drug`, `OTC`, `Administration Route`   |
| Procedure  | `Diagnostic Test`, `Therapeutic Surgery`              |

#### Graph Edges (Relationships) — **Must implement in Phase 3:**
| UMLS Edge Name      | Source Node                    | Target Node              |
|---------------------|-------------------------------|--------------------------|
| `manifestation_of`  | Symptom (`T184`)              | Disease (`T047`)         |
| `treats`            | Medication (`T121`/`T200`) / Procedure (`T061`) | Disease/Symptom |
| `causes` / `affects`| Disease (`T047`)              | Symptom or Disease       |
| `contraindicates`   | Medication                    | Medication               |

---

### Phase 1: Data Preparation ✅

**Scripts written:**
- `prepare_data.py` — Loads/mocks the MedDialog dataset and outputs clean raw dialogues as JSON.
- `annotate_data.py` — Sends raw dialogues to an LLM to extract UMLS entities in JSON format.

**Output file:** `meddialog_annotated.json`

```json
[
  {
    "dialogue_id": "1",
    "raw_text": "Patient: I have a severe headache and fever...\nDoctor: Take ibuprofen and rest.",
    "annotations": {
      "entities": [
        {"text": "headache", "label": "Symptom"},
        {"text": "fever",    "label": "Symptom"},
        {"text": "viral infection", "label": "Disease"},
        {"text": "ibuprofen", "label": "Medication"}
      ]
    }
  }
]
```

> **For Phase 3:** The `meddialog_annotated.json` file is the seed data. Feed the raw entity strings from the `annotations.entities` array into your Entity Linker (SapBERT) to resolve them to UMLS CUIs for graph node construction.

---

### Phase 2: Hierarchical NER Model Training ✅

**Script written:** `train_ner.py` (runs on Google Colab T4 GPU)

**Model class:** `HierarchicalBioBert(PreTrainedModel)`
- Base: `emilyalsentzer/Bio_ClinicalBERT` (110M params, pre-trained on MIMIC-III EHR data)
- **`classifier_level_1`** — Linear head predicting 5 coarse UMLS classes
- **`classifier_level_2`** — Linear head predicting 11 fine-grained sub-classes
- **Loss Function:** `Total_Loss = L1_CrossEntropy + (0.5 × L2_CrossEntropy)`

**After full training (with real MedDialog data), this model produces:**
```python
{
    "logits_level_1": Tensor[batch, seq_len, 5],   # DIS/SYM/MED/PRO/O
    "logits_level_2": Tensor[batch, seq_len, 11],  # Active Condition / Rx Drug / etc.
}
```

> **For Phase 3:** The NER model is the **runtime entity extractor**. When a live query comes in, the model extracts entity text spans. Those spans are then linked to UMLS CUIs via **SapBERT + FAISS** (see Entity Normalization below) and matched against your Knowledge Graph.

---

### Entity Linking Strategy (Bridge between Phase 2 → Phase 3)

The NER model extracts **raw text strings** (e.g. `"bad headache"`). Phase 3 needs **UMLS CUIs** (e.g. `C0018681`). The bridge is:

1. **SapBERT** (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) encodes the raw string into a 768-dim vector.
2. A pre-built **FAISS index** maps that vector to the nearest UMLS concept via cosine similarity.
3. The resolved CUI becomes a node lookup key in your Knowledge Graph.

---

## Project Structure (All 6 Phases)

```
spark_chatbot/
│
├── 📁 phase0_ontology/
│   └── ontology_schema.md           # UMLS TUI definitions and edge schema
│
├── 📁 phase1_data/
│   ├── prepare_data.py              # ✅ Done — loads/mocks MedDialog dataset
│   ├── annotate_data.py             # ✅ Done — LLM entity annotation script
│   ├── meddialog_sample.json        # Raw dialogues
│   └── meddialog_annotated.json     # ✅ Annotated output — feed to Phase 3
│
├── 📁 phase2_ner_model/
│   ├── train_ner.py                 # ✅ Done — HierarchicalBioBert training script (Colab)
│   └── biobert_hierarchical_ner/    # Saved model weights after training
│
├── 📁 phase3_knowledge_graph/       # 👈 YOUR PHASE — build this
│   ├── build_graph.py               # Parse UMLS + build Neo4j/NetworkX graph
│   ├── entity_linker.py             # SapBERT + FAISS entity normalization (CUI lookup)
│   ├── update_graph.py              # Script to continuously update graph with new data
│   └── graph_schema.md              # Node types, edge types, and CUI index spec
│
├── 📁 phase4_graph_embeddings/      # ON HOLD (separate team)
│   ├── metapath2vec.py              # Graph embedding generation
│   ├── lsh_index.py                 # FAISS Locality Sensitive Hashing index
│   └── patient_graph_builder.py     # Builds per-patient subgraph from NER output
│
├── 📁 phase5_llm_pipeline/          # ON HOLD (separate team)
│   ├── llm1_context_retrieval.py    # Retrieves & summarizes matched graph context
│   ├── llm2_clinical_reasoning.py   # Medical reasoning engine (CoT LLM)
│   └── llm3_response_generation.py  # Translates clinical reasoning → patient response
│
├── 📁 phase6_deployment/            # ON HOLD (separate team)
│   ├── api/
│   │   └── main.py                  # FastAPI chat endpoint
│   └── frontend/
│       └── index.html               # Simple chat UI
│
└── venv/                            # Python virtual environment
```

---

## What Phase 3 Should Build

### Inputs available to you:
1. `meddialog_annotated.json` — entities with text strings and coarse labels
2. The UMLS Metathesaurus dataset (download from UMLS Licensing Portal)
3. The ontology schema from Phase 0 (node types + edge types)

### Outputs expected from Phase 3:
1. A populated **Knowledge Graph** (NetworkX or Neo4j) where:
   - Nodes = UMLS concepts (identified by CUI), typed as Disease/Symptom/Medication/Procedure
   - Edges = filtered UMLS relationships: `manifestation_of`, `treats`, `causes`, `contraindicates`
2. A **SapBERT + FAISS entity linker** that can resolve raw text strings to UMLS CUIs at runtime (this bridges Phase 2 NER output → Phase 3 graph lookup)
3. An **update pipeline** that allows new MedDialog annotations to be merged into the graph incrementally

### Recommended libraries:
- `networkx` (lightweight graph) or `neo4j` (production graph DB)
- `faiss-cpu` / `faiss-gpu` — nearest neighbor search for entity linking
- `transformers` — to run SapBERT (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`)
- `umls-downloader` or manual MRREL/MRCONSO .RRF file parsing for UMLS data

---

## Key Design Constraint

> When filtering UMLS relationships for the graph, **only include these 4 edge types** (from Phase 0): `manifestation_of`, `treats`, `causes`, `contraindicates`. The UMLS Metathesaurus contains millions of other administrative/legacy edges (e.g. `mapped_to`, `has_version`) — ignore all of them to keep the graph lightweight and fast.

---

*Report generated from Phase 0/1/2 implementation. Contact the Phase 0-2 team for questions about the NER model or dataset format.*
