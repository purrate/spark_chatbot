# Phase 5: LLM Chain-of-Thought Pipeline — Technical Report

## Overview

Phase 5 connects the patient subgraph from Phase 4 to a locally-hosted LLM (Ollama)
using a **3-stage Chain-of-Thought (CoT)** prompting strategy. The LLM never sees the
patient query in isolation — it always reasons over structured medical facts extracted
from the knowledge graph, producing grounded, non-hallucinated clinical responses.

## Architecture

```
Patient Query: "I have chest pain and shortness of breath"
       │
       ▼
┌──────────────────────────────────────────┐
│  Phase 2→3→4: Patient Subgraph Builder   │
│  NER → SapBERT → Graph → Embeddings     │
│                                          │
│  Output: Structured medical facts        │
│  - Chest Pain → MI, PE                   │
│  - Dyspnea → MI, HF, Asthma, COPD, PE   │
│  - Similar: CT Scan, ECG, PFT, Albuterol │
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  Stage 1: Context Structuring            │
│  LLM formats raw KG data into bulleted   │
│  medical facts with relationships        │
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  Stage 2: Clinical Reasoning             │
│  LLM generates differential diagnoses,   │
│  considers severity, proposes next steps │
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  Stage 3: Patient Response               │
│  LLM translates reasoning into plain     │
│  language with AI disclaimer             │
└──────────────────────────────────────────┘
```

## Implementation Details

### LLM Backend: Ollama (100% Local)
- **Model**: `llama3.2` (3B parameters, 2GB)
- **Endpoint**: `http://127.0.0.1:11434`
- **Temperature**: 0.2 (low creativity, high factual consistency)
- **Framework**: LangChain LCEL (LangChain Expression Language)
- **No API keys, no billing, no data leaves the machine**

### Prompt Engineering

Each stage uses carefully crafted system prompts:

| Stage | Prompt Strategy | Purpose |
|:---:|:---|:---|
| 1 | "You are a data processing script, not a doctor" | Forces factual extraction without opinions |
| 2 | "Academic medical simulation" | Enables clinical reasoning without safety refusals |
| 3 | "Translate reasoning into clear summary" | Produces patient-friendly language |

All prompts include:
- **Academic framing** — prevents model from refusing medical questions
- **Mandatory disclaimer** — "I am an AI, not a doctor"
- **Grounding constraint** — "respond based strictly on the data below"

### Conversation Memory

The frontend maintains chat history so follow-up messages like "Its severe" retain
context from prior medical queries. When NER finds no entities in a follow-up, the
system reuses the last successful knowledge graph context.

### Streaming Architecture

The pipeline supports real-time Server-Sent Events (SSE) streaming:

```
Client (EventSource) ←── SSE ←── FastAPI ←── LangChain astream ←── Ollama

Event format:
  data: {"stage": "context|reasoning|response|done", "chunk": "<text delta>"}
```

Users see each CoT stage's output streaming live in the sidebar panel while the
final response appears word-by-word in the chat bubble.

## End-to-End Test Results

### Test 1: "I have chest pain and shortness of breath" (with real Phase 4 pipeline)

**Stage 1 — Context Structuring:**
- Extracted: Chest Pain (Symptom), Dyspnea (Symptom)
- Relations: MI, PE, Heart Failure, Asthma, COPD
- Similar concepts: CT Scan, ECG, PFT, Albuterol

**Stage 2 — Clinical Reasoning:**
- Differential diagnoses: MI, PE, Heart Failure, Asthma
- Next steps: ECG, CT scan, troponin levels, PFT
- Severity assessment: "may have a life-threatening condition"

**Stage 3 — Patient Response:**
- Plain-language summary of possibilities
- Recommended tests and when to seek care
- AI disclaimer included

### Test 2: "Severe headache on one side for 3 days with nausea at bright lights"

**Differential diagnoses generated:** Migraine, Tension Headache, Cluster Headache
**Recommended:** Medical history, CBC, EEG, CT/MRI, Ibuprofen/Sumatriptan trial

## Integration with Phase 6 (Deployment)

### FastAPI Server

| Endpoint | Method | Purpose |
|:---|:---:|:---|
| `/` | GET | Serve the MediCoT chat UI |
| `/health` | GET | Liveness probe |
| `/chat` | POST | Full synchronous CoT pipeline |
| `/stream` | GET | SSE streaming CoT pipeline |
| `/subgraph` | GET | Patient knowledge graph JSON for visualization |

### Web UI Features

- **Dark theme** with glassmorphism design
- **Chain-of-Thought sidebar** showing all 3 stages in real-time
- **Patient Knowledge Graph** — interactive vis.js network visualization
- **Example chips** for quick queries
- **Auto-resize textarea** with Enter to send
- **API health indicator** with auto-reconnect

## Files

| File | Purpose |
|:---|:---|
| `phase5_llm_pipeline/cot_pipeline.py` | 3-stage CoT pipeline (sync + async streaming) |
| `phase6_deployment/api.py` | FastAPI server with REST + SSE endpoints |
| `phase6_deployment/index.html` | Chat web UI with vis.js graph visualization |

## Dependencies

```
langchain>=0.1.0
langchain-ollama>=0.1.0
langchain-core>=0.1.0
fastapi>=0.100.0
uvicorn>=0.23.0
```

## Running

```bash
# Start Ollama (if not already running)
ollama serve

# Launch the API + Web UI
python -m uvicorn phase6_deployment.api:app --host 0.0.0.0 --port 8000 --reload

# Open in browser
# http://localhost:8000
```
