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
├── 📁 phase5_llm_pipeline/              # ✅ Done
│   ├── __init__.py
│   └── cot_pipeline.py                  # 3-stage LLM Chain of Thought (Ollama)
│
├── 📁 phase6_deployment/                # ✅ Done
│   ├── __init__.py
│   ├── api.py                           # FastAPI chat & stream endpoints
│   └── index.html                       # Real-time streaming UI with CoT panel
│
└── venv/
```

---

## Completed Work: Phase 4 (Graph Embeddings) ✅

### Phase 4: Graph Representation Learning & Subgraph Building
**Directory:** `phase4_graph_embeddings/`

This phase bridges the structural knowledge graph with the generative LLM step, giving the chatbot the ability to recall specific subgraphs and find conceptually related medical terms.

### Scripts & Outputs
| File | Role |
|------|------|
| `metapath2vec.py` | Generates 128-dimensional structural embeddings for all CUI nodes using PyG (PyTorch Geometric) random walks, saving `node_embeddings.pkl`. |
| `lsh_index.py` | Builds a `faiss` LSH (IndexFlatIP) cosine similarity index (`embedding_index.faiss`) using the embeddings to quickly find "similar concepts" at inference time. |
| `patient_graph_builder.py` | The main inference script. Given a patient query, it extracts entities, pulls 1-hop relations natively from the Phase 3 graph, queries the FAISS index for conceptually similar terms, and exports a unified JSON context for the LLM. |

### Serialised Outputs Created
- `node_embeddings.pkl`: The raw 128-D vector lookup dictionary keyed by UMLS CUI.
- `embedding_index.faiss`: The compiled FAISS index, allowing microsecond Top-K searches.
- `index_cui_map.json`: Maps FAISS integer IDs back to the string CUIs.

The `build_patient_subgraph` function in `patient_graph_builder.py` serves as the official integration point, passing the structured subgraphs directly into Phase 5.

---

## Completed Work: Phase 5 & 6 (LLM Pipeline & Deployment) ✅

### Phase 5: Chain of Thought (CoT) LLM Pipeline
**Location:** `spark_chatbot/phase5_llm_pipeline/cot_pipeline.py`

This phase integrates the Phase 4 knowledge graph output with an offline, privacy-first local LLM.

**Architecture:**
- **Framework:** `langchain` and `langchain-ollama`
- **Model:** `llama3.2` running locally via Ollama.
- **Pipeline:** Runs as a 3-stage LangChain (LCEL) sequence:
  1. **Context Retrieval:** Takes raw JSON knowledge graph output from Phase 4 and structures it into bulleted facts. Uses "academic simulation" prompt structures to bypass aggressive medical safety filters on local models.
  2. **Clinical Reasoning:** Generates an internal clinical hypothesis containing differential diagnoses and next steps based purely on the structured KG context.
  3. **Response Drafting:** Synthesises the clinical reasoning into an empathetic, plain-language patient response with medical disclaimers.

### Phase 6: API Deployment & User Interface
**Location:** `spark_chatbot/phase6_deployment/`
- **API:** `api.py` (FastAPI)
- **Frontend:** `index.html` (Vanilla JS/CSS)

**Deployment:**
- **Backend:** A lightweight `uvicorn` server exposing `/chat` (sync) and `/stream` (async Server-Sent Events).
- **Run Command:** `python -m uvicorn spark_chatbot.phase6_deployment.api:app --host 0.0.0.0 --port 8000 --reload`
- **Frontend:** A modern, dark-themed UI that visualises the chatbot's Chain of Thought in real-time. The UI is served directly at `http://localhost:8000/`.

*Note: If running Ollama inside WSL while the API runs in Windows, `OLLAMA_HOST=0.0.0.0 ollama serve` is required to allow the necessary cross-environment port bindings.*

---

## Key Design Constraints (carry forward to Phase 4/5)

> 1. **Only 4 edge types** are in the graph: `manifestation_of`, `treats`, `causes`, `contraindicates`. All UMLS filtering was applied in Phase 3. Do NOT re-filter.
> 2. **CUI is the universal key** linking Phase 2 NER → Phase 3 graph → Phase 4 embeddings → Phase 5 prompts.
> 3. **Mock mode** is available in all Phase 3 scripts (`--mock` flag) — use this for development/testing without GPU or UMLS licence.

---

*Report updated after Phase 3 completion. Contact the Phase 0–3 team with questions about the NER model, dataset format, or knowledge graph.*
