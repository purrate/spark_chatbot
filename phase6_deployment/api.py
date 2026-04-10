"""
api.py
Phase 5 – Medical CoT Chatbot API

Endpoints
---------
GET  /health
    Liveness probe. Returns {"status": "ok"}.

POST /chat
    Full synchronous CoT call.
    Request body:  { "query": "...", "raw_kg_data": "..." }
    Response body: { "structured_context": "...", "clinical_reasoning": "...", "final_response": "..." }

GET  /stream
    Server-Sent Events (SSE) stream – yields partial tokens from each of the 3 CoT stages.
    Query params: query (required), raw_kg_data (optional, defaults to "No KG data provided.")
    Event format: data: {"stage": "<context|reasoning|response|done>", "chunk": "<text>"}

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase5_llm_pipeline.cot_pipeline import process_patient_query, stream_patient_query

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Medical CoT Chatbot API",
    description="Phase 5: Chain of Thought LLM Pipeline",
    version="1.0.0",
)

# Allow all origins so the standalone index.html (file://) can reach the API.
# Tighten this in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str
    raw_kg_data: str = "No knowledge graph data provided."


class ChatResponse(BaseModel):
    structured_context: str
    clinical_reasoning: str
    final_response: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["UI"])
def serve_ui():
    """Serve the MediCoT Chat UI."""
    ui_path = os.path.join(os.path.dirname(__file__), "index.html")
    return FileResponse(ui_path, media_type="text/html")


@app.get("/health", tags=["Meta"])
def health_check():
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, tags=["CoT Pipeline"])
def chat(req: ChatRequest):
    """
    Run the full Chain-of-Thought pipeline synchronously and return all three
    intermediate outputs plus the final patient-friendly response.
    """
    try:
        result = process_patient_query(
            query=req.query,
            raw_kg_data=req.raw_kg_data,
        )
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    return ChatResponse(**result)


@app.get("/stream", tags=["CoT Pipeline"])
async def chat_stream(
    query: str = Query(..., description="Patient's question or symptom description"),
    raw_kg_data: str = Query(
        default="No knowledge graph data provided.",
        description="Serialised KG facts retrieved for this query (optional)",
    ),
):
    """
    Stream the Chain-of-Thought pipeline token-by-token via Server-Sent Events.

    Each event is a JSON object:
        { "stage": "context"|"reasoning"|"response"|"done", "chunk": "<text delta>" }

    The `done` event signals end-of-stream.
    """

    async def event_generator():
        try:
            async for sse_line in stream_patient_query(query=query, raw_kg_data=raw_kg_data):
                yield sse_line
        except EnvironmentError as e:
            import json
            yield f"data: {json.dumps({'stage': 'error', 'chunk': str(e)})}\n\n"
        except Exception as e:
            import json
            yield f"data: {json.dumps({'stage': 'error', 'chunk': f'Pipeline error: {e}'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Disable Nginx buffering if behind proxy
        },
    )


@app.get("/subgraph", tags=["Knowledge Graph"])
def get_subgraph(
    query: str = Query(..., description="Patient's question or symptom description"),
):
    """
    Return the patient subgraph JSON for visualization.
    This shows what entities the NER found, how they link to UMLS concepts,
    and what relationships exist in the knowledge graph.
    """
    try:
        from phase4_graph_embeddings.patient_graph_builder import build_patient_subgraph
        result = build_patient_subgraph(query)
        return result
    except Exception as e:
        return {"error": str(e), "input_text": query, "subgraph_context": []}


@app.get("/pipeline", tags=["Pipeline Trace"])
def pipeline_trace(
    query: str = Query(..., description="Patient's question or symptom description"),
):
    """
    Run the full Phase 2→3→4 pipeline and return intermediate results
    from each phase along with timing data for visualization.
    """
    import time
    import json as _json
    result = {"input_text": query, "phases": []}

    # ── Phase 2: NER ──
    t0 = time.time()
    ner_entities = []
    try:
        from evaluate_ner import load_model, predict
        model, tokenizer = load_model()
        ner_entities = predict(model, tokenizer, query)
    except Exception as e:
        ner_entities = []
    t_ner = round(time.time() - t0, 2)

    result["phases"].append({
        "phase": 2,
        "name": "NER Extraction",
        "icon": "🔬",
        "time_s": t_ner,
        "details": [
            {"text": e["text"], "label": e["label"], "conf": round(e.get("conf", 0), 2)}
            for e in ner_entities
        ],
    })

    # ── Phase 3a: Entity Linking ──
    t0 = time.time()
    linked = []
    try:
        from phase3_knowledge_graph.entity_linker import EntityLinker
        linker = EntityLinker()
        index_dir = os.path.join("phase3_knowledge_graph", "sapbert_faiss_index")
        if os.path.exists(os.path.join(index_dir, "umls.faiss")):
            linker.load_index(index_dir)
        for ent in ner_entities:
            hits = linker.link(ent["text"], top_k=1)
            if hits:
                linked.append({
                    "text": ent["text"],
                    "cui": hits[0]["cui"],
                    "name": hits[0]["name"],
                    "score": round(hits[0]["score"], 3),
                })
            else:
                linked.append({"text": ent["text"], "cui": None, "name": "—", "score": 0})
    except Exception:
        pass
    t_link = round(time.time() - t0, 2)

    result["phases"].append({
        "phase": 3,
        "name": "Entity Linking",
        "icon": "🔗",
        "time_s": t_link,
        "details": linked,
    })

    # ── Phase 3b: Graph Lookup ──
    t0 = time.time()
    graph_rels = []
    try:
        import pickle, networkx as nx
        graph_path = os.path.join("phase3_knowledge_graph", "knowledge_graph.gpickle")
        if os.path.exists(graph_path):
            with open(graph_path, "rb") as f:
                G = pickle.load(f)
            for ent in linked:
                cui = ent.get("cui")
                if cui and cui in G:
                    outgoing = []
                    for _, target, data in G.out_edges(cui, data=True):
                        tgt_node = G.nodes.get(target, {})
                        outgoing.append({
                            "rel": data.get("relation", "related_to"),
                            "target": tgt_node.get("name", target),
                            "type": tgt_node.get("type", "?"),
                        })
                    graph_rels.append({
                        "entity": ent["name"],
                        "cui": cui,
                        "relations": outgoing,
                    })
    except Exception:
        pass
    t_graph = round(time.time() - t0, 2)

    result["phases"].append({
        "phase": "3b",
        "name": "Graph Relations",
        "icon": "🕸️",
        "time_s": t_graph,
        "details": graph_rels,
    })

    # ── Phase 4: Embedding Similarity ──
    t0 = time.time()
    similar = []
    try:
        import pickle as _pickle, numpy as np
        emb_path = os.path.join("phase4_graph_embeddings", "node_embeddings.pkl")
        idx_path = os.path.join("phase4_graph_embeddings", "embedding_index.faiss")
        map_path = os.path.join("phase4_graph_embeddings", "index_cui_map.json")
        if os.path.exists(emb_path) and os.path.exists(idx_path):
            import faiss
            with open(emb_path, "rb") as f:
                embeddings = _pickle.load(f)
            with open(map_path, "r") as f:
                cui_list = _json.load(f)
            index = faiss.read_index(idx_path)
            graph_path2 = os.path.join("phase3_knowledge_graph", "knowledge_graph.gpickle")
            with open(graph_path2, "rb") as f:
                G2 = _pickle.load(f)
            for ent in linked:
                cui = ent.get("cui")
                if cui and cui in embeddings:
                    vec = embeddings[cui].reshape(1, -1).astype(np.float32)
                    scores, indices = index.search(vec, 4)
                    sims = []
                    for i, idx_val in enumerate(indices[0]):
                        if idx_val < len(cui_list):
                            s_cui = cui_list[idx_val]
                            if s_cui == cui:
                                continue
                            node = G2.nodes.get(s_cui, {})
                            sims.append({
                                "name": node.get("name", s_cui),
                                "type": node.get("type", "?"),
                                "score": round(float(scores[0][i]), 3),
                            })
                    similar.append({"entity": ent["name"], "similar": sims[:3]})
    except Exception:
        pass
    t_emb = round(time.time() - t0, 2)

    result["phases"].append({
        "phase": 4,
        "name": "Embedding Similarity",
        "icon": "📊",
        "time_s": t_emb,
        "details": similar,
    })

    return result
