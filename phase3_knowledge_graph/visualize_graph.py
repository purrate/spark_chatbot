"""
visualize_graph.py  — Phase 3: Knowledge Graph
------------------------------------------------
Two visualisation modes:

  1. Static PNG  (matplotlib + networkx)
       python visualize_graph.py --mode static

  2. Interactive HTML  (pyvis)  ← recommended — hover nodes, zoom, drag
       python visualize_graph.py --mode interactive
       then open: phase3_knowledge_graph/knowledge_graph.html

  Filter to a single domain:
       python visualize_graph.py --mode interactive --domain cardiology

Dependencies:
    pip install matplotlib pyvis
"""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Optional

import networkx as nx
import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─── Colour palette (node types) ─────────────────────────────────────────────

NODE_COLORS = {
    "Disease":            "#E74C3C",   # red
    "Symptom":            "#F39C12",   # orange
    "Medication":         "#2ECC71",   # green
    "Procedure":          "#3498DB",   # blue
    "HealthCareActivity": "#9B59B6",   # purple
    "Unknown":            "#95A5A6",   # grey
}

EDGE_COLORS = {
    "manifestation_of": "#F39C12",
    "treats":           "#2ECC71",
    "causes":           "#E74C3C",
    "contraindicates":  "#8E44AD",
}

# ─── Domain keyword filters ───────────────────────────────────────────────────
# CUIs belonging to each clinical domain (node must have one of these CUIs
# OR be a direct neighbour of a node in this set)

DOMAIN_CUIS = {
    "cardiology":     {"C0018787","C0007222","C0020538","C0018801","C0003811",
                       "C0003873","C0917996","C0007787","C0085593","C0013404",
                       "C0004093","C0004057","C0699142","C0939537","C0012265",
                       "C0699894","C0025219","C0002800","C0003513","C0012862",
                       "C0013516","C0009566","C0018761","C0018760","C0199176"},
    "pulmonology":    {"C0004096","C0024117","C0032285","C0034069","C0035243",
                       "C0010200","C0014442","C0034642","C0034245","C0040945"},
    "endocrinology":  {"C0011849","C0011854","C0011860","C0020676","C0020550",
                       "C0029456","C0700184","C0020461","C0025598","C0012862",
                       "C0041375","C0430169","C0017665"},
    "neurology":      {"C0038454","C0014544","C0018193","C0002736","C0030567",
                       "C0018681","C0012833","C0042571","C0020740","C0008024",
                       "C0024485","C0040945"},
    "infectious":     {"C0042029","C0009450","C0019034","C0011644","C0015967",
                       "C0027497","C0010200","C0030827","C0699428","C0042048",
                       "C0009403"},
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_graph(graph_dir: str = "phase3_knowledge_graph") -> nx.DiGraph:
    path = Path(graph_dir) / "knowledge_graph.gpickle"
    if not path.exists():
        print(f"[ERROR] Graph not found at {path}. Run build_graph.py --mock first.")
        sys.exit(1)
    with open(path, "rb") as f:
        G = pickle.load(f)
    print(f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def filter_by_domain(G: nx.DiGraph, domain: str) -> nx.DiGraph:
    """Return a subgraph keeping only nodes in the given clinical domain."""
    if domain not in DOMAIN_CUIS:
        print(f"[WARN] Unknown domain '{domain}'. Valid: {list(DOMAIN_CUIS)}. Showing full graph.")
        return G
    seed = DOMAIN_CUIS[domain]
    # include seed nodes + their direct neighbours
    keep = set()
    for n in G.nodes():
        if n in seed:
            keep.add(n)
            keep.update(G.predecessors(n))
            keep.update(G.successors(n))
    sub = G.subgraph(keep).copy()
    print(f"Domain '{domain}': {sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges")
    return sub


# ─── Static PNG visualisation ─────────────────────────────────────────────────

def plot_static(G: nx.DiGraph, output_path: str = "phase3_knowledge_graph/knowledge_graph.png"):
    print("Generating static PNG …")

    # Layout
    try:
        pos = nx.kamada_kawai_layout(G)
    except Exception:
        pos = nx.spring_layout(G, seed=42, k=2.5)

    node_colors = [NODE_COLORS.get(G.nodes[n].get("type_l1", "Unknown"), "#95A5A6") for n in G.nodes()]
    edge_colors = [EDGE_COLORS.get(G.edges[u, v].get("rel", ""), "#BDC3C7") for u, v in G.edges()]
    labels      = {n: G.nodes[n].get("name", n)[:18] for n in G.nodes()}  # truncate long names

    fig, ax = plt.subplots(figsize=(22, 16), facecolor="#1A1A2E")
    ax.set_facecolor("#1A1A2E")

    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=600, alpha=0.92)
    nx.draw_networkx_labels(G, pos, labels, ax=ax,
                            font_size=6, font_color="white", font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=ax,
                           edge_color=edge_colors,
                           arrows=True, arrowsize=12,
                           width=1.2, alpha=0.75,
                           connectionstyle="arc3,rad=0.1")

    # Legend
    legend_handles = [
        mpatches.Patch(color=c, label=lbl) for lbl, c in NODE_COLORS.items() if lbl != "Unknown"
    ] + [
        mpatches.Patch(color=c, label=f"edge: {lbl}") for lbl, c in EDGE_COLORS.items()
    ]
    ax.legend(handles=legend_handles, loc="upper left",
              facecolor="#2C2C54", edgecolor="white",
              labelcolor="white", fontsize=8, framealpha=0.85)

    ax.set_title("Phase 3 — Clinical Knowledge Graph", color="white", fontsize=14, pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {output_path}")


# ─── Interactive HTML visualisation (pyvis) ───────────────────────────────────

def plot_interactive(G: nx.DiGraph, output_path: str = "phase3_knowledge_graph/knowledge_graph.html"):
    try:
        from pyvis.network import Network
    except ImportError:
        print("[ERROR] pyvis not installed. Run:  pip install pyvis")
        sys.exit(1)

    print("Generating interactive HTML …")

    net = Network(
        height="900px", width="100%",
        bgcolor="#1A1A2E", font_color="white",
        directed=True,
        notebook=False,
    )
    net.barnes_hut(gravity=-12000, central_gravity=0.4,
                   spring_length=180, spring_strength=0.04,
                   damping=0.09)

    # Nodes
    for node, data in G.nodes(data=True):
        l1    = data.get("type_l1", "Unknown")
        name  = data.get("name", node)
        l2    = data.get("type_l2", "")
        color = NODE_COLORS.get(l1, "#95A5A6")
        title = (
            f"<b>{name}</b><br>"
            f"CUI: {node}<br>"
            f"Type: {l1} › {l2}<br>"
            f"Sources: {', '.join(data.get('sources', []))}"
        )
        net.add_node(node, label=name, color=color, title=title,
                     size=18, font={"size": 12, "color": "white"})

    # Edges
    for src, tgt, data in G.edges(data=True):
        rel   = data.get("rel", "")
        color = EDGE_COLORS.get(rel, "#BDC3C7")
        src_name = G.nodes[src].get("name", src)
        tgt_name = G.nodes[tgt].get("name", tgt)
        title = f"{src_name} —[{rel}]→ {tgt_name}"
        net.add_edge(src, tgt, label=rel, color=color, title=title,
                     arrows="to", font={"size": 9, "color": "#ECF0F1"},
                     smooth={"type": "curvedCW", "roundness": 0.15})

    # Control panel
    net.show_buttons(filter_=["physics"])
    net.save_graph(output_path)
    print(f"Saved → {output_path}")
    print("Open the file in your browser to explore the graph interactively.")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 3 — Visualise Knowledge Graph")
    parser.add_argument("--mode",   choices=["static", "interactive"], default="interactive",
                        help="static = PNG via matplotlib | interactive = HTML via pyvis")
    parser.add_argument("--graph",  type=str, default="phase3_knowledge_graph",
                        help="Directory containing knowledge_graph.gpickle")
    parser.add_argument("--domain", type=str, default=None,
                        choices=list(DOMAIN_CUIS.keys()),
                        help="Filter graph to a single clinical domain")
    parser.add_argument("--out",    type=str, default=None,
                        help="Override output file path")
    args = parser.parse_args()

    G = load_graph(args.graph)

    if args.domain:
        G = filter_by_domain(G, args.domain)

    if args.mode == "static":
        out = args.out or f"{args.graph}/knowledge_graph.png"
        plot_static(G, out)
    else:
        out = args.out or f"{args.graph}/knowledge_graph.html"
        plot_interactive(G, out)


if __name__ == "__main__":
    main()
