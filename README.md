# 🧬 MediCoT — Medical Chain-of-Thought AI Chatbot

An autonomous medical chatbot that uses **Named Entity Recognition**, a **Medical Knowledge Graph**, **Graph Embeddings**, and **LLM Chain-of-Thought reasoning** to answer patient queries with grounded, non-hallucinated clinical responses.

> ⚠️ **Disclaimer**: This is an academic research project. It does not provide medical diagnoses. Always consult a licensed healthcare professional.

## Architecture

```
Patient Query: "I have chest pain and shortness of breath"
    │
    ▼ Phase 2: BioBERT NER
    Entities: ["chest pain" (Symptom), "shortness of breath" (Symptom)]
    │
    ▼ Phase 3: SapBERT Entity Linking
    CUIs: [C0007787 (Chest Pain), C0013404 (Dyspnea)]
    │
    ▼ Phase 3: Knowledge Graph Lookup
    Relations: MI, PE, Heart Failure, Asthma, COPD
    │
    ▼ Phase 4: Graph Embedding Similarity
    Similar: CT Scan, ECG, PFT, Albuterol
    │
    ▼ Phase 5: LLM Chain-of-Thought (Ollama)
    Stage 1: Context Structuring → Stage 2: Clinical Reasoning → Stage 3: Patient Response
    │
    ▼ Phase 6: Web UI (FastAPI + vis.js)
    Interactive chat with pipeline visualization & knowledge graph
```

## Quick Start

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) (for local LLM)

### Setup (from scratch)

```bash
# 1. Clone & install
git clone https://github.com/YOUR_USERNAME/spark_chatbot.git
cd spark_chatbot
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Run the full pipeline (generates data, trains model, builds graph)
python setup_pipeline.py

# 3. Install Ollama and pull a model
ollama pull llama3.2

# 4. Launch the chatbot
python -m uvicorn phase6_deployment.api:app --host 0.0.0.0 --port 8000

# 5. Open http://localhost:8000
```

### Skip training (use existing model)
If you already have a trained model in `phase2_ner_model/`:
```bash
python setup_pipeline.py --skip-train
```

## Project Structure

```
spark_chatbot/
├── data/                          # Training & test data
│   ├── meddialog_annotated.json
│   ├── meddialog_annotated_synthetic.json
│   └── meddialog_test_set.json
├── docs/                          # Technical reports
│   ├── phase1_and_phase2_report.md
│   ├── phase3_report.md
│   ├── phase4_report.md
│   └── phase5_report.md
├── phase3_knowledge_graph/        # Knowledge graph + entity linker
│   ├── build_graph.py
│   ├── build_sapbert_index.py
│   ├── entity_linker.py
│   ├── phase2_to_phase3.py
│   └── graph_schema.md
├── phase4_graph_embeddings/       # Graph embeddings + similarity
│   ├── metapath2vec.py
│   ├── lsh_index.py
│   └── patient_graph_builder.py
├── phase5_llm_pipeline/           # LLM Chain-of-Thought
│   └── cot_pipeline.py
├── phase6_deployment/             # Web API + Chat UI
│   ├── api.py
│   └── index.html
├── generate_synthetic_data.py     # Phase 1: training data generation
├── generate_test_data.py          # Phase 1: test data generation
├── train_ner.py                   # Phase 2: NER model training
├── evaluate_ner.py                # Phase 2: NER evaluation
├── setup_pipeline.py              # One-command full setup
├── requirements.txt
└── README.md
```

## Phases

| Phase | Component | Description |
|:---:|:---|:---|
| 0 | Ontology | Hierarchical medical entity labels (Disease, Symptom, Medication, Procedure) |
| 1 | Data Generation | 250 synthetic training + 20 test medical dialogues |
| 2 | NER Model | Fine-tuned Bio_ClinicalBERT with hierarchical classification heads (F1=84.3%) |
| 3 | Knowledge Graph | 121-node UMLS-based graph + SapBERT entity linker |
| 4 | Graph Embeddings | Node2Vec (PPMI+SVD) 128-dim embeddings + FAISS similarity index |
| 5 | LLM Pipeline | 3-stage CoT reasoning via Ollama (llama3.2) |
| 6 | Deployment | FastAPI server + interactive web UI with pipeline visualization |

## Web UI Features

- 🔬 **Full Pipeline Trace** — Watch NER, linking, graph, embeddings process in real-time
- 🔗 **Interactive Knowledge Graph** — vis.js network showing entities, diseases, and relationships
- 🧠 **Chain-of-Thought Panel** — See context structuring, clinical reasoning, and response drafting
- 💬 **Streaming Responses** — Token-by-token LLM output via Server-Sent Events
- 📊 **Accumulated Graph** — Graph grows across conversation as patient describes more symptoms

## Tech Stack

| Layer | Technology |
|:---|:---|
| NER | Bio_ClinicalBERT (HuggingFace Transformers) |
| Entity Linking | SapBERT + FAISS |
| Knowledge Graph | NetworkX (121 UMLS concepts) |
| Embeddings | Custom Node2Vec (NumPy + SciPy + sklearn) |
| LLM | Ollama (llama3.2) + LangChain |
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS + vis.js |

## License

MIT License — see [LICENSE](LICENSE)
