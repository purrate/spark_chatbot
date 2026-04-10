# Phase 3 Report: Knowledge Graph + Entity Linking

## Objective

Bridge the NER model's raw entity output to structured medical reasoning by:
1. Building a UMLS-based knowledge graph of medical relationships
2. Implementing a neural entity linker (SapBERT + FAISS) to map text → UMLS codes
3. Creating an end-to-end pipeline: Raw Text → NER → Entity Linking → Graph Context

---

## Component 1: Knowledge Graph

### Architecture

The knowledge graph is a directed graph (`networkx.DiGraph`) where:
- **Nodes** = UMLS medical concepts (diseases, symptoms, medications, procedures)
- **Edges** = Medical relationships between concepts

### Graph Statistics

| Metric | Count |
|:---|:---:|
| **Total Nodes** | 121 |
| **Total Edges** | 127 |

### Node Distribution by Type

| Entity Type | Count | Examples |
|:---|:---:|:---|
| Disease | 43 | Hypertension, Diabetes T2, Asthma, Depression, GERD |
| Medication | 36 | Ibuprofen, Metformin, Sertraline, Omeprazole |
| Symptom | 27 | Headache, Fever, Chest Pain, Heartburn, Joint Pain |
| Procedure | 12 | ECG, MRI, CT Scan, Blood Test, Spirometry |
| HealthCareActivity | 3 | BP Monitoring, Glucose Monitoring, Physical Therapy |

### Edge Distribution by Type

| Relationship | Count | Meaning | Example |
|:---|:---:|:---|:---|
| `treats` | 63 | Medication/Procedure treats Disease/Symptom | Ibuprofen → Fever |
| `manifestation_of` | 46 | Symptom is a clinical sign of Disease | Headache → Migraine |
| `causes` | 14 | Disease leads to another condition | Hypertension → Stroke |
| `contraindicates` | 4 | Two medications should not be combined | Warfarin ✗ Aspirin |

### Clinical Domains Covered

| Domain | Key Concepts |
|:---|:---|
| Cardiology | MI, HTN, Heart Failure, AFib, CAD, Aspirin, Warfarin, ECG |
| Pulmonology | Asthma, COPD, Pneumonia, Bronchitis, Albuterol, Spirometry |
| Endocrinology | Diabetes T1/T2, Hypothyroidism, Obesity, Metformin, Insulin |
| Neurology | Migraine, Stroke, Epilepsy, ADHD, Sumatriptan, MRI |
| Infectious Disease | Viral Infection, Pneumonia, UTI, Strep Throat, Penicillin |
| Psychiatry | Depression, Anxiety, Insomnia, Sertraline, Alprazolam |
| Gastroenterology | GERD, Food Poisoning, Omeprazole |
| Musculoskeletal | Arthritis, Osteoporosis, Gout, Allopurinol |
| Dermatology | Eczema, Acne, Hydrocortisone |
| Allergy | Allergic Rhinitis, Loratadine |

### Node Schema

```python
{
    "cui": "C0018681",           # UMLS Concept Unique Identifier
    "name": "Headache",          # Canonical preferred name
    "type_l1": "Symptom",        # Coarse category
    "type_l2": "Primary Symptom",# Fine-grained sub-type
    "tui": "T184",               # UMLS Semantic Type Identifier
    "sources": ["MOCK"]          # Data provenance
}
```

### Data Source

The graph currently uses a curated mock dataset. For production, `build_graph.py` includes complete parsers for UMLS Metathesaurus `.RRF` files:
- `MRCONSO.RRF` — Concept names
- `MRSTY.RRF` — Semantic types (TUI → L1 label mapping)
- `MRREL.RRF` — Relationships (filtered to 4 allowed edge types)

---

## Component 2: SapBERT Entity Linker

### The Problem
The NER model outputs raw text (`"headache"`, `"chest pain"`, `"bad headache"`), but the Knowledge Graph uses UMLS CUI codes (`C0018681`). A semantic matching system is needed to bridge this gap.

### The Solution
**SapBERT** (Self-Alignment Pretraining for Biomedical Entity Representations) is a specialized transformer model that maps biomedical text into a 768-dimensional vector space where synonymous concepts cluster together.

### How It Works

```
Input: "bad headache"
    ↓
SapBERT Tokenizer → Token IDs
    ↓
SapBERT Transformer (12 layers)
    ↓
CLS Token → 768-dim vector
    ↓
L2 Normalize
    ↓
FAISS IndexFlatIP (cosine similarity search)
    ↓
Top Match: "Headache" (C0018681) score=0.84
```

### Index Details

| Parameter | Value |
|:---|:---|
| Model | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` |
| Vector Dimension | 768 |
| Index Type | FAISS IndexFlatIP (inner product = cosine after L2 norm) |
| Concepts Indexed | 121 |
| Index File | `sapbert_faiss_index/umls.faiss` |
| Metadata File | `sapbert_faiss_index/metadata.json` |

### Semantic Matching Results

| Input (Free Text) | Matched UMLS Concept | CUI | Score |
|:---|:---|:---|:---:|
| "bad headache" | Headache | C0018681 | 0.841 |
| "high temperature" | Fever | C0015967 | 0.667 |
| "pain reliever tablet" | Headache | C0018681 | 0.419 |
| "chest pain" | Chest Pain | C0007787 | **1.000** |
| "sugar disease" | Diabetes Mellitus | C0011849 | 0.624 |
| "trouble breathing" | Dyspnea | C0013404 | 0.738 |

> **Key Insight:** The linker understands *semantic meaning*, not just keywords. "sugar disease" correctly maps to "Diabetes Mellitus" despite zero word overlap.

---

## Component 3: Phase 2 → Phase 3 Bridge Pipeline

### Architecture

```
Raw Patient Text
    ↓
Phase 2 HierarchicalBioBert NER
    ↓ (entity text + L1 label + confidence)
SapBERT Entity Linker
    ↓ (UMLS CUI + match score)
Knowledge Graph 1-Hop Lookup
    ↓ (outgoing + incoming edges)
Structured JSON (ready for Phase 5 LLM)
```

### End-to-End Test

**Input:** `"I have a severe headache and fever. Doctor prescribed ibuprofen."`

#### Step 1 — NER Extraction
| Entity | Label | Confidence |
|:---|:---|:---:|
| headache | Symptom | 0.99 |
| fever | Symptom | 0.99 |
| ibuprofen | Medication | 1.00 |

#### Step 2 — Entity Linking
| Entity | UMLS CUI | Concept Name | Score |
|:---|:---|:---|:---:|
| headache | C0018681 | Headache | 1.000 |
| fever | C0015967 | Fever | 1.000 |
| ibuprofen | C0020740 | Ibuprofen | 1.000 |

#### Step 3 — Graph Context

**Headache (C0018681):**
| Direction | Relationship | Connected Concept | Type |
|:---|:---|:---|:---|
| Outgoing | manifestation_of | Migraine | Disease |
| Outgoing | manifestation_of | Viral Infection | Disease |
| Incoming | treats | Ibuprofen | Medication |
| Incoming | treats | Acetaminophen | Medication |
| Incoming | causes | Stroke | Disease |

**Fever (C0015967):**
| Direction | Relationship | Connected Concept | Type |
|:---|:---|:---|:---|
| Outgoing | manifestation_of | Viral Infection | Disease |
| Outgoing | manifestation_of | Pneumonia | Disease |
| Outgoing | manifestation_of | Hepatitis | Disease |
| Outgoing | manifestation_of | UTI | Disease |
| Incoming | treats | Ibuprofen | Medication |
| Incoming | treats | Acetaminophen | Medication |

**Ibuprofen (C0020740):**
| Direction | Relationship | Connected Concept | Type |
|:---|:---|:---|:---|
| Outgoing | treats | Migraine | Disease |
| Outgoing | treats | Headache | Symptom |
| Outgoing | treats | Fever | Symptom |
| Outgoing | treats | Viral Infection | Disease |
| Outgoing | treats | Arthritis | Disease |

---

## Files

| File | Purpose | Run Command |
|:---|:---|:---|
| `build_graph.py` | Build knowledge graph (mock or UMLS) | `python phase3_knowledge_graph/build_graph.py --mock` |
| `build_sapbert_index.py` | Build FAISS index from graph nodes | `python phase3_knowledge_graph/build_sapbert_index.py` |
| `entity_linker.py` | SapBERT + FAISS entity linking module | Imported by other scripts |
| `phase2_to_phase3.py` | End-to-end bridge pipeline | `python phase3_knowledge_graph/phase2_to_phase3.py --model phase2_ner_model/biobert_hierarchical_ner --text "..."` |
| `visualize_graph.py` | Generate interactive HTML visualization | `python phase3_knowledge_graph/visualize_graph.py` |
| `graph_schema.md` | Node/edge schema documentation | Reference |

## How to Reproduce

```bash
# 1. Build the knowledge graph
python phase3_knowledge_graph/build_graph.py --mock

# 2. Build the SapBERT FAISS index (downloads ~400MB model on first run)
python phase3_knowledge_graph/build_sapbert_index.py

# 3. Generate the interactive visualization
python phase3_knowledge_graph/visualize_graph.py
# Open phase3_knowledge_graph/knowledge_graph.html in your browser

# 4. Test the full pipeline
python phase3_knowledge_graph/phase2_to_phase3.py \
    --model phase2_ner_model/biobert_hierarchical_ner \
    --text "I have a severe headache and fever. Doctor prescribed ibuprofen."
```

## Hugging Face API Calls

During execution, you may see HTTP requests to `huggingface.co`. These are **version checks only** — no patient data is transmitted:

| Log Entry | Meaning |
|:---|:---|
| `HEAD .../config.json → 200 OK` | Local cache is up-to-date, no download needed |
| `HEAD .../model.safetensors → 404` | File not available in safetensors format, falls back to pytorch |
| `307 Temporary Redirect` | Normal CDN routing |

To run fully offline: `set HF_HUB_OFFLINE=1`
