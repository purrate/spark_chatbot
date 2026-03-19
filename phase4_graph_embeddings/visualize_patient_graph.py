"""
Phase 4 — Patient Subgraph Visualization
------------------------------------------
Generates interactive pyvis HTML visualizations of a patient's subgraph.

Node highlighting:
  - Direct mentions (from NER) → gold border, larger
  - Neighbour nodes (1-hop KG) → standard colours, medium
  - Similar concepts (FAISS)   → dashed border, smaller

Usage:
  python -m spark_chatbot.phase4_graph_embeddings.visualize_patient_graph \\
      --patient-id "test-patient-001"
"""

import os
import argparse
import tempfile
from typing import Optional

import networkx as nx

# Colour palette matching Phase 3 visualize_graph.py
NODE_COLORS = {
    "Disease":            "#E74C3C",
    "Symptom":            "#F39C12",
    "Medication":         "#2ECC71",
    "Procedure":          "#3498DB",
    "HealthCareActivity": "#9B59B6",
    "Unknown":            "#95A5A6",
}

EDGE_COLORS = {
    "manifestation_of": "#F39C12",
    "treats":           "#2ECC71",
    "causes":           "#E74C3C",
    "contraindicates":  "#8E44AD",
}

# Source-based border styles
SOURCE_STYLES = {
    "direct":    {"border_color": "#FFD700", "border_width": 4, "size_multiplier": 1.5},
    "neighbour": {"border_color": "#FFFFFF", "border_width": 2, "size_multiplier": 1.0},
    "similar":   {"border_color": "#95A5A6", "border_width": 1, "size_multiplier": 0.7},
}


def generate_patient_graph_html(G: nx.DiGraph, patient_id: str = "") -> str:
    """
    Generate an interactive HTML string from a patient's subgraph.

    Args:
        G:          NetworkX DiGraph (patient subgraph from PatientDB.load_subgraph())
        patient_id: Patient session ID (for display)

    Returns:
        HTML string containing the full pyvis visualization
    """
    try:
        from pyvis.network import Network
    except ImportError:
        return "<html><body><h2>pyvis not installed. Run: pip install pyvis</h2></body></html>"

    if G.number_of_nodes() == 0:
        return _empty_graph_html(patient_id)

    net = Network(
        height="100%", width="100%",
        bgcolor="#0c0e14", font_color="white",
        directed=True,
        notebook=False,
    )
    net.barnes_hut(
        gravity=-8000, central_gravity=0.3,
        spring_length=150, spring_strength=0.04,
        damping=0.09,
    )

    # ── Add nodes ─────────────────────────────────────────────────────────
    for node, data in G.nodes(data=True):
        l1       = data.get("type_l1", "Unknown")
        name     = data.get("name", node)
        l2       = data.get("type_l2", "")
        source   = data.get("source", "neighbour")
        relevance = data.get("relevance", 0.0)

        base_color = NODE_COLORS.get(l1, "#95A5A6")
        style      = SOURCE_STYLES.get(source, SOURCE_STYLES["neighbour"])
        size       = int(18 * style["size_multiplier"] + 8 * relevance)

        # Source badge
        source_badge = {
            "direct": "🎯 Direct mention",
            "neighbour": "🔗 KG neighbour",
            "similar": "🔍 Similar concept",
        }.get(source, source)

        title = (
            f"<b>{name}</b><br>"
            f"CUI: {node}<br>"
            f"Type: {l1} › {l2}<br>"
            f"Source: {source_badge}<br>"
            f"Relevance: {relevance:.2f}"
        )

        net.add_node(
            node,
            label=name,
            color={
                "background": base_color,
                "border": style["border_color"],
                "highlight": {"background": base_color, "border": "#FFFFFF"},
            },
            borderWidth=style["border_width"],
            borderWidthSelected=style["border_width"] + 2,
            title=title,
            size=size,
            font={"size": 12, "color": "white"},
            shape="dot" if source != "direct" else "star",
        )

    # ── Add edges ─────────────────────────────────────────────────────────
    for src, tgt, data in G.edges(data=True):
        rel   = data.get("rel", "")
        color = EDGE_COLORS.get(rel, "#BDC3C7")
        src_name = G.nodes[src].get("name", src)
        tgt_name = G.nodes[tgt].get("name", tgt)
        title = f"{src_name} —[{rel}]→ {tgt_name}"

        net.add_edge(
            src, tgt,
            label=rel, color=color, title=title,
            arrows="to",
            font={"size": 9, "color": "#ECF0F1"},
            smooth={"type": "curvedCW", "roundness": 0.15},
        )

    # ── Generate HTML ─────────────────────────────────────────────────────
    # Save to a temp file, read it, then patch the HTML
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as f:
        tmp_path = f.name
    net.save_graph(tmp_path)

    with open(tmp_path, "r", encoding="utf-8") as f:
        html = f.read()
    os.unlink(tmp_path)

    # Inject a legend and custom styling
    legend_html = _build_legend_html(G, patient_id)
    html = html.replace("</body>", f"{legend_html}</body>")

    return html


def _empty_graph_html(patient_id: str) -> str:
    """Return a placeholder HTML when the patient has no subgraph yet."""
    return f"""<!DOCTYPE html>
<html><head><style>
  body {{ background: #0c0e14; color: #737a94; font-family: 'Inter', sans-serif;
         display: flex; align-items: center; justify-content: center; height: 100vh; }}
  .msg {{ text-align: center; }}
  .msg h3 {{ color: #e8eaf2; }}
</style></head><body>
<div class="msg">
  <h3>🔬 No Patient Graph Yet</h3>
  <p>Send a message describing your symptoms to build your patient knowledge graph.</p>
  <p style="font-size: 0.75rem;">Patient ID: {patient_id}</p>
</div>
</body></html>"""


def _build_legend_html(G: nx.DiGraph, patient_id: str) -> str:
    """Build a floating legend overlay for the graph visualization."""
    # Count nodes by source
    source_counts = {}
    for _, data in G.nodes(data=True):
        src = data.get("source", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    legend_items = []
    source_icons = {
        "direct": ("🎯", "#FFD700", "Direct mention"),
        "neighbour": ("🔗", "#FFFFFF", "KG neighbour"),
        "similar": ("🔍", "#95A5A6", "Similar concept"),
    }
    for src, (icon, color, label) in source_icons.items():
        count = source_counts.get(src, 0)
        if count > 0:
            legend_items.append(
                f'<div style="display:flex;align-items:center;gap:6px;">'
                f'<span>{icon}</span>'
                f'<span style="color:{color};font-weight:600;">{label}</span>'
                f'<span style="color:#737a94;">({count})</span></div>'
            )

    type_items = []
    for type_name, color in NODE_COLORS.items():
        if type_name == "Unknown":
            continue
        count = sum(1 for _, d in G.nodes(data=True) if d.get("type_l1") == type_name)
        if count > 0:
            type_items.append(
                f'<div style="display:flex;align-items:center;gap:6px;">'
                f'<div style="width:10px;height:10px;border-radius:50%;background:{color};"></div>'
                f'<span>{type_name}</span>'
                f'<span style="color:#737a94;">({count})</span></div>'
            )

    return f"""
<div style="position:fixed;top:12px;left:12px;background:rgba(12,14,20,0.92);
            border:1px solid rgba(255,255,255,0.08);border-radius:12px;
            padding:14px 18px;font-family:'Inter',sans-serif;color:#e8eaf2;
            font-size:0.78rem;z-index:999;backdrop-filter:blur(10px);max-width:220px;">
  <div style="font-weight:700;font-size:0.7rem;letter-spacing:0.1em;
              text-transform:uppercase;color:#737a94;margin-bottom:8px;">
    Patient Subgraph
  </div>
  <div style="margin-bottom:10px;font-size:0.7rem;color:#737a94;">
    {G.number_of_nodes()} nodes · {G.number_of_edges()} edges
  </div>

  <div style="font-weight:600;font-size:0.68rem;color:#737a94;margin-bottom:4px;">SOURCE</div>
  <div style="display:flex;flex-direction:column;gap:3px;margin-bottom:10px;">
    {''.join(legend_items)}
  </div>

  <div style="font-weight:600;font-size:0.68rem;color:#737a94;margin-bottom:4px;">TYPE</div>
  <div style="display:flex;flex-direction:column;gap:3px;">
    {''.join(type_items)}
  </div>
</div>
"""


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Patient Subgraph")
    parser.add_argument("--patient-id", type=str, required=True,
                        help="Patient session ID to visualize")
    parser.add_argument("--out", type=str, default=None,
                        help="Output HTML file path")
    parser.add_argument("--text", type=str, default=None,
                        help="If provided, build subgraph first then visualize")
    args = parser.parse_args()

    # Optionally build subgraph first
    if args.text:
        from spark_chatbot.phase4_graph_embeddings.patient_graph_builder import build_patient_subgraph
        result = build_patient_subgraph(args.text, patient_id=args.patient_id)
        print(f"Built subgraph: {result['node_count']} nodes, {result['edge_count']} edges")

    from spark_chatbot.phase4_graph_embeddings.patient_db import PatientDB
    db = PatientDB()
    G = db.load_subgraph(args.patient_id)

    html = generate_patient_graph_html(G, patient_id=args.patient_id)

    out_path = args.out or f"patient_graph_{args.patient_id}.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✓ Saved visualization → {out_path}")
    print(f"  Open in browser to explore the patient subgraph interactively.")
