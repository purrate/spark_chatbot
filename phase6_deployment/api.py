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
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
from pydantic import BaseModel
import os

from spark_chatbot.phase5_llm_pipeline.cot_pipeline import process_patient_query, stream_patient_query

# Patient graph visualization
try:
    from spark_chatbot.phase4_graph_embeddings.patient_db import PatientDB
    from spark_chatbot.phase4_graph_embeddings.visualize_patient_graph import generate_patient_graph_html
    GRAPH_VIZ_AVAILABLE = True
except ImportError:
    GRAPH_VIZ_AVAILABLE = False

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
    patient_id: str = None


class ChatResponse(BaseModel):
    structured_context: str
    clinical_reasoning: str
    final_response: str
    patient_id: str = None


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
            patient_id=req.patient_id,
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
    patient_id: str = Query(
        default=None,
        description="Patient session ID for persistent subgraph tracking",
    ),
):
    """
    Stream the Chain-of-Thought pipeline token-by-token via Server-Sent Events.

    Each event is a JSON object:
        { "stage": "context"|"reasoning"|"response"|"graph"|"done", "chunk": "<text delta>" }

    The `graph` event is emitted first with patient subgraph metadata.
    The `done` event signals end-of-stream.
    """

    async def event_generator():
        try:
            async for sse_line in stream_patient_query(
                query=query, raw_kg_data=raw_kg_data, patient_id=patient_id
            ):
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
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/patient-graph", tags=["Patient Graph"])
def get_patient_graph(
    patient_id: str = Query(..., description="Patient session ID"),
):
    """
    Return an interactive HTML visualization of the patient's accumulated subgraph.
    """
    if not GRAPH_VIZ_AVAILABLE:
        return HTMLResponse(
            "<html><body><h3>Graph visualization not available</h3></body></html>",
            media_type="text/html",
        )

    db = PatientDB()
    G = db.load_subgraph(patient_id)
    html = generate_patient_graph_html(G, patient_id=patient_id)
    return HTMLResponse(content=html, media_type="text/html")
