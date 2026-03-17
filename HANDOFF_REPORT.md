# Autonomous Medical Chatbot — Handoff Report
## For: Phase 4 (Graph Embeddings) & Phase 5 (LLM Pipeline) Developers

---

## Project Overview

This project is an **Autonomous Medical Chatbot** that extracts clinical entities from patient-doctor conversations, maps them to UMLS (Unified Medical Language System) concepts, and uses a Graph + Chain of Thought LLM pipeline to answer medical questions intelligently.

The architecture spans 6 phases. **Phases 0, 1, 2, and 3 are complete.** This report explains exactly what was built and what outputs your phase should consume.

---

## Completed Work (Your Context)

### Phase 0: Ontology & Schema Design ✅

We defined a strict two-level entity taxonomy. The Knowledge Graph models these exact entity types as nodes:

#### Level 1 (Coarse UMLS Categories)
| Label Code | Entity Type          | UMLS Semantic Type (TUI) |
|------------|----------------------|--------------------------|
| `DIS`      | Disease              | `T047`                   |
| `SYM`      | Symptom              | `T184`                   |
| `MED`      | Medication           | `T121`, `T200`           |
| `PRO`      | Procedure            | `T060`, `T061`           |
| `HCA`      | HealthCareActivity   | `T058`                   |

#### Level 2 (Fine-Grained Sub-types, node properties in the graph)
| L1 Entity  | L2 Sub-types                                          |
|------------|-------------------------------------------------------|
| Disease    | `Active Condition`, `Medical History`, `Pathologic Function` |
| Symptom    | `Primary Symptom`, `Associated Pain`                  |
| Medication | `Prescription Drug`, `OTC`, `Administration Route`   |
| Procedure  | `Diagnostic Test`, `Therapeutic Surgery`              |

#### Graph Edges (Relationships)
| UMLS Edge Name      | Source Node                                  | Target Node            |
|---------------------|----------------------------------------------|------------------------|
| `manifestation_of`  | Symptom (`T184`)                             | Disease (`T047`)       |
| `treats`            | Medication (`T121`/`T200`) / Procedure (`T061`) | Disease/Symptom     |
| `causes` / `affects`| Disease (`T047`)                             | Symptom or Disease     |
| `contraindicates`   | Medication                                   | Medication             |

---

### Phase 1: Data Preparation ✅

**Scripts:** `prepare_data.py`, `annotate_data.py`
**Output file:** `meddialog_annotated.json`

```json
[
  {
    "dialogue_id": "1",
    "raw_text": "Patient: I have a severe headache and fever...\nDoctor: Take ibuprofen and rest.",
    "annotations": {
      "entities": [
        {"text": "headache",         "label": "Symptom"},
        {"text": "fever",            "label": "Symptom"},
        {"text": "viral infection",  "label": "Disease"},
        {"text": "ibuprofen",        "label": "Medication"}
      ]
    }
  }
]
```

---

### Phase 2: Hierarchical NER Model Training ✅

**Script:** `train_ner.py` (runs on Google Colab T4 GPU)
**Saved weights:** `phase2_ner_model/biobert_hierarchical_ner/`

**Model class:** `HierarchicalBioBert(PreTrainedModel)`
- Base: `emilyalsentzer/Bio_ClinicalBERT` (110M params, pre-trained on MIMIC-III EHR data)
- **`classifier_level_1`** — Linear head predicting 5 coarse UMLS classes
- **`classifier_level_2`** — Linear head predicting 11 fine-grained sub-classes
- **Loss Function:** `Total_Loss = L1_CrossEntropy + (0.5 × L2_CrossEntropy)`

**Model output at runtime:**
```python
{
    "logits_level_1": Tensor[batch, seq_len, 5],   # DIS/SYM/MED/PRO/O
    "logits_level_2": Tensor[batch, seq_len, 11],  # Active Condition / Rx Drug / etc.
    "hidden_states":  ...                           # for downstream embedding use
}
```

**Label maps (required for decoding):**
```python
L1_ID2LABEL = {0:"O", 1:"Disease", 2:"Symptom", 3:"Medication", 4:"Procedure"}
L2_ID2LABEL = {
    0:"O", 1:"Active Condition", 2:"Medical History", 3:"Pathologic Function",
    4:"Primary Symptom", 5:"Associated Pain", 6:"Prescription Drug",
    7:"OTC", 8:"Administration Route", 9:"Diagnostic Test", 10:"Therapeutic Surgery"
}
```

---

### Phase 3: Knowledge Graph ✅

**Directory:** `phase3_knowledge_graph/`

#### Scripts built

| Script | Purpose | Run command |
|--------|---------|-------------|
| `build_graph.py` | Parses UMLS .RRF files (or mock data) and builds NetworkX DiGraph | `python phase3_knowledge_graph/build_graph.py --mock` |
| `entity_linker.py` | SapBERT + FAISS entity normaliser — maps raw text → UMLS CUI | Used as a module |
| `update_graph.py` | Incrementally merges new annotated dialogues into the graph | `python phase3_knowledge_graph/update_graph.py --mock` |
| `visualize_graph.py` | Static PNG and interactive HTML visualisation | `python phase3_knowledge_graph/visualize_graph.py --mode interactive` |
| `phase2_to_phase3.py` | **End-to-end bridge**: raw text → NER → CUI linking → graph context | `python phase3_knowledge_graph/phase2_to_phase3.py --mock --text "..."` |

#### Graph statistics (mock / dev graph)

| Metric | Count |
|--------|-------|
| **Total nodes** | **76** |
| **Total edges** | **91** |
| Disease nodes | 27 |
| Symptom nodes | 16 |
| Medication nodes | 18 |
| Procedure nodes | 12 |
| HealthCareActivity nodes | 3 |
| `manifestation_of` edges | 27 |
| `treats` edges | 43 |
| `causes` edges | 17 |
| `contraindicates` edges | 4 |

**Clinical domains covered:** Cardiology · Pulmonology · Endocrinology · Neurology · Infectious Disease

#### Serialised outputs (what Phase 4 reads)

| File | Description |
|------|-------------|
| `phase3_knowledge_graph/knowledge_graph.gpickle` | Serialised `networkx.DiGraph` — **primary Phase 4 input** |
| `phase3_knowledge_graph/knowledge_graph_nodes.csv` | Node manifest (CUI, name, type_l1, type_l2, tui, sources) |
| `phase3_knowledge_graph/knowledge_graph_edges.csv` | Edge manifest (src, tgt, rel, source_vocab, confidence) |
| `phase3_knowledge_graph/sapbert_faiss_index/` | FAISS index + metadata for entity linking at runtime |
| `phase3_knowledge_graph/knowledge_graph.html` | Interactive graph viewer (open in browser) |

#### How to load the graph (Phase 4 boilerplate)

```python
import pickle
import networkx as nx

with open("phase3_knowledge_graph/knowledge_graph.gpickle", "rb") as f:
    G: nx.DiGraph = pickle.load(f)

# Node access
node = G.nodes["C0018787"]
# -> {"name": "Myocardial Infarction", "type_l1": "Disease",
#     "type_l2": "Active Condition", "tui": "T047", "sources": ["MOCK"]}

# Neighbour traversal
for src, tgt, data in G.out_edges("C0018787", data=True):
    print(data["rel"], tgt, G.nodes[tgt]["name"])
# -> causes  C0018801  Heart Failure
```

#### Phase 2 → Phase 3 bridge output format

`phase2_to_phase3.py` produces this structured dict (ready for Phase 5 LLM input):

```python
{
  "input_text": "Patient has headache and fever, prescribed ibuprofen.",
  "entities": [
    {
      "text":       "headache",
      "label":      "Symptom",
      "type_l2":    "Primary Symptom",
      "cui":        "C0018681",
      "cui_name":   "Headache",
      "link_score": 1.0,
      "graph_context": {
        "in_graph": True,
        "outgoing": [
          {"rel": "manifestation_of", "target_cui": "C0018193",
           "target_name": "Migraine", "target_type": "Disease"}
        ],
        "incoming": [
          {"rel": "treats", "source_cui": "C0020740",
           "source_name": "Ibuprofen", "source_type": "Medication"},
          {"rel": "causes", "source_cui": "C0038454",
           "source_name": "Stroke", "source_type": "Disease"}
        ]
      }
    }
    // ... more entities
  ]
}
```

#### Entity Linker (SapBERT + FAISS) — for runtime use in Phase 4/5

```python
from phase3_knowledge_graph.entity_linker import EntityLinker

linker = EntityLinker()
linker.load_index("phase3_knowledge_graph/sapbert_faiss_index")

result = linker.link("bad headache", top_k=1)
# -> [{"cui": "C0018681", "name": "Headache", "score": 0.97}]
```

> **Build the real SapBERT index** (run once on GPU/Colab after downloading UMLS MRCONSO.RRF):
> ```python
> linker.build_index(cui_list, name_list, save_dir="phase3_knowledge_graph/sapbert_faiss_index")
> ```

#### Installed dependencies

```
networkx==3.1  pandas==2.0.3  tqdm==4.65  faiss-cpu==1.10.0
torch==2.7.0   transformers==4.46.0  pyvis (HTML visualiser)
```

Install command: `pip install --prefer-binary faiss-cpu networkx pandas tqdm pyvis transformers torch`

---

## Project Structure (All 6 Phases)

```
spark_chatbot/
│
├── 📁 phase0_ontology/
│   └── ontology_schema.md               # UMLS TUI definitions and edge schema
│
├── 📁 phase1_data/
│   ├── prepare_data.py                  # ✅ Done
│   ├── annotate_data.py                 # ✅ Done
│   ├── meddialog_sample.json
│   └── meddialog_annotated.json         # ✅ Phase 1 output — seed data
│
├── 📁 phase2_ner_model/
│   ├── train_ner.py                     # ✅ Done — run on Colab T4
│   └── biobert_hierarchical_ner/        # Saved model weights after training
│
├── 📁 phase3_knowledge_graph/           # ✅ Done — all scripts below
│   ├── build_graph.py                   # UMLS parser + NetworkX graph builder
│   ├── entity_linker.py                 # SapBERT + FAISS CUI resolver
│   ├── update_graph.py                  # Incremental graph updater
│   ├── visualize_graph.py               # PNG + interactive HTML visualiser
│   ├── phase2_to_phase3.py              # Phase 2 NER → Phase 3 graph bridge
│   ├── graph_schema.md                  # Full node/edge spec + TUI map
│   ├── knowledge_graph.gpickle          # ✅ Serialised graph — PRIMARY OUTPUT
│   ├── knowledge_graph_nodes.csv        # Node manifest
│   ├── knowledge_graph_edges.csv        # Edge manifest
│   ├── knowledge_graph.png              # Static visualisation
│   ├── knowledge_graph.html             # Interactive visualisation (open in browser)
│   └── sapbert_faiss_index/             # SapBERT FAISS index (build on GPU)
│
├── 📁 phase4_graph_embeddings/          # 👈 NEXT — build this
│   ├── metapath2vec.py                  # Graph embedding generation
│   ├── lsh_index.py                     # FAISS LSH index for embedding lookup
│   └── patient_graph_builder.py         # Per-patient subgraph from NER output
│
├── 📁 phase5_llm_pipeline/              # 👈 AFTER Phase 4
│   ├── llm1_context_retrieval.py        # Retrieves & summarises matched graph context
│   ├── llm2_clinical_reasoning.py       # Medical reasoning engine (CoT LLM)
│   └── llm3_response_generation.py      # Clinical reasoning → patient response
│
├── 📁 phase6_deployment/
│   ├── api/main.py                      # FastAPI chat endpoint
│   └── frontend/index.html              # Chat UI
│
└── venv/
```

---

## What Phase 4 Should Build

### Inputs available
1. `phase3_knowledge_graph/knowledge_graph.gpickle` — 76-node NetworkX DiGraph
2. `phase3_knowledge_graph/knowledge_graph_nodes.csv` — node metadata
3. `phase2_to_phase3.py` — run this at inference time to get entity graph context for a patient query

### Outputs expected from Phase 4
1. **Metapath2Vec embeddings** — 128-dim vector per CUI node, capturing structural position in the graph
2. **FAISS LSH index** over those embeddings — for fast "similar concept" lookup
3. **`patient_graph_builder.py`** — takes a patient's entity list (from `phase2_to_phase3.py` output) and builds a per-patient subgraph with embedding similarity scores

### Recommended libraries
- `torch-geometric` or `pecanpy` / `node2vec` — for Metapath2Vec / random-walk embeddings
- `faiss-cpu` — already installed
- `numpy`, `networkx` — already installed

### Key design constraint
> Embeddings must be keyed by UMLS CUI (string) so they can be joined back to the graph nodes using `G.nodes[cui]`. Do **not** use integer indices — CUIs must remain the primary key throughout Phase 4 and 5.

---

## What Phase 5 Should Build

### Inputs available
1. Per-patient graph context JSON from `phase2_to_phase3.py`
2. Phase 4 Metapath2Vec embeddings + FAISS LSH index
3. Raw patient-doctor dialogue text

### LLM pipeline (3 chained calls)

| LLM | Input | Output |
|-----|-------|--------|
| **LLM 1 — Context Retrieval** | Entity CUIs + graph neighbourhood + embedding nearest-neighbours | Condensed 1-paragraph clinical context summary |
| **LLM 2 — Clinical Reasoning** | Context summary + patient query | Chain-of-thought clinical reasoning (differential diagnosis, treatment plan) |
| **LLM 3 — Response Generation** | Clinical reasoning output | Plain-language patient-safe response |

### Recommended models
- `gpt-4o` / `claude-3.5-sonnet` — LLM 2 & 3 (need chain-of-thought capability)
- `BioMedLM` or `BioGPT` — LLM 1 context retrieval (domain-specialised)
- Alternatively: one model with structured prompts + `langchain` chaining

### Graph context format for LLM prompt injection

Use the `phase2_to_phase3.py` output directly. Example prompt template for LLM 2:

```
You are a clinical reasoning assistant.

Patient complaint: "{raw_text}"

Identified clinical entities and their knowledge-graph context:
{for each entity in entities}
  - {text} ({label}, CUI: {cui})
    → treats / manifestation_of / causes: {outgoing}
    ← caused_by / manifested_by: {incoming}

Based on this structured clinical context, reason step-by-step about:
1. Most likely diagnosis
2. Recommended treatment
3. Any medication contraindicates to watch for
```

---

## Key Design Constraints (carry forward to Phase 4/5)

> 1. **Only 4 edge types** are in the graph: `manifestation_of`, `treats`, `causes`, `contraindicates`. All UMLS filtering was applied in Phase 3. Do NOT re-filter.
> 2. **CUI is the universal key** linking Phase 2 NER → Phase 3 graph → Phase 4 embeddings → Phase 5 prompts.
> 3. **Mock mode** is available in all Phase 3 scripts (`--mock` flag) — use this for development/testing without GPU or UMLS licence.

---

*Report updated after Phase 3 completion. Contact the Phase 0–3 team with questions about the NER model, dataset format, or knowledge graph.*
