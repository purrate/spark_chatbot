"""
Phase 4 — Step 1: Node2Vec Graph Embedding Generation
------------------------------------------------------
Implements Node2Vec from scratch (no external node2vec/gensim dependency).

Algorithm:
  1. Generate biased random walks on the knowledge graph
  2. Build a PPMI (Positive Pointwise Mutual Information) co-occurrence matrix
  3. Apply Truncated SVD to get dense 128-dim embeddings

This gives equivalent results to Word2Vec-based Node2Vec but uses only
numpy + sklearn (already installed).

Output: phase4_graph_embeddings/node_embeddings.pkl
        {cui_string: np.array(128,)}
"""

import os
import pickle
import json
import random
import numpy as np
import networkx as nx
from collections import Counter
from scipy.sparse import lil_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
GRAPH_PATH   = "phase3_knowledge_graph/knowledge_graph.gpickle"
OUTPUT_DIR   = "phase4_graph_embeddings"
OUTPUT_EMB   = os.path.join(OUTPUT_DIR, "node_embeddings.pkl")
OUTPUT_MAP   = os.path.join(OUTPUT_DIR, "index_cui_map.json")

# ──────────────────────────────────────────────────────────────
# Node2Vec hyper-parameters
# ──────────────────────────────────────────────────────────────
EMBEDDING_DIM  = 128
WALK_LENGTH    = 80
NUM_WALKS      = 10
P              = 1.0     # return parameter (1 = neutral)
Q              = 0.5     # in-out parameter (<1 = DFS-biased → structural)
WINDOW         = 5       # context window for co-occurrence
SEED           = 42


def load_graph(path: str) -> nx.DiGraph:
    if os.path.exists(path):
        print(f"Loading graph from {path}...")
        with open(path, "rb") as f:
            return pickle.load(f)
    else:
        print(f"[ERROR] {path} not found. Run: python phase3_knowledge_graph/build_graph.py --mock")
        exit(1)


def _compute_walk_probabilities(G_undirected, p=1.0, q=0.5):
    """
    Precompute transition probabilities for biased 2nd-order random walks.
    Returns: {(prev, curr): [list_of_(neighbor, weight)]}
    """
    alias_edges = {}
    for src, dst in G_undirected.edges():
        for prev, curr in [(src, dst), (dst, src)]:
            neighbors = list(G_undirected.neighbors(curr))
            probabilities = []
            for nbr in neighbors:
                if nbr == prev:
                    # Return to previous node
                    probabilities.append(1.0 / p)
                elif G_undirected.has_edge(nbr, prev):
                    # Neighbor is also connected to prev (BFS-like)
                    probabilities.append(1.0)
                else:
                    # Neighbor is farther from prev (DFS-like)
                    probabilities.append(1.0 / q)
            # Normalize
            total = sum(probabilities)
            probabilities = [pr / total for pr in probabilities]
            alias_edges[(prev, curr)] = list(zip(neighbors, probabilities))
    return alias_edges


def _random_walk(G_undirected, start, walk_length, alias_edges):
    """Generate a single biased random walk starting from `start`."""
    walk = [start]
    neighbors = list(G_undirected.neighbors(start))
    if not neighbors:
        return walk

    # First step: uniform random
    walk.append(random.choice(neighbors))

    for _ in range(walk_length - 2):
        curr = walk[-1]
        prev = walk[-2]

        key = (prev, curr)
        if key in alias_edges and alias_edges[key]:
            nbrs, probs = zip(*alias_edges[key])
            next_node = random.choices(nbrs, weights=probs, k=1)[0]
            walk.append(next_node)
        else:
            # Fallback: uniform from neighbors
            nbrs = list(G_undirected.neighbors(curr))
            if not nbrs:
                break
            walk.append(random.choice(nbrs))

    return walk


def generate_walks(G: nx.DiGraph, num_walks=NUM_WALKS, walk_length=WALK_LENGTH):
    """Generate all random walks over the graph."""
    G_undirected = G.to_undirected()
    nodes = list(G_undirected.nodes())
    print(f"Graph: {len(nodes)} nodes, {G_undirected.number_of_edges()} undirected edges")

    print(f"Precomputing walk transition probabilities (p={P}, q={Q})...")
    alias_edges = _compute_walk_probabilities(G_undirected, p=P, q=Q)

    print(f"Generating {num_walks} walks of length {walk_length} per node...")
    random.seed(SEED)
    all_walks = []
    for walk_iter in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = _random_walk(G_undirected, node, walk_length, alias_edges)
            all_walks.append(walk)

    print(f"  Total walks: {len(all_walks)}, avg length: {np.mean([len(w) for w in all_walks]):.1f}")
    return all_walks, nodes


def walks_to_embeddings(walks, nodes, dim=EMBEDDING_DIM, window=WINDOW):
    """
    Convert random walks to node embeddings using PPMI + SVD.
    
    This is the matrix factorization equivalent of Skip-gram Word2Vec,
    proven to give equivalent results (Levy & Goldberg, 2014).
    """
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    # Build co-occurrence matrix
    print(f"Building co-occurrence matrix (window={window})...")
    cooccurrence = lil_matrix((n, n), dtype=np.float32)

    for walk in walks:
        indices = [node_to_idx[w] for w in walk]
        for center_pos, center_idx in enumerate(indices):
            for w in range(1, window + 1):
                # Look left
                if center_pos - w >= 0:
                    ctx_idx = indices[center_pos - w]
                    cooccurrence[center_idx, ctx_idx] += 1.0
                # Look right
                if center_pos + w < len(indices):
                    ctx_idx = indices[center_pos + w]
                    cooccurrence[center_idx, ctx_idx] += 1.0

    cooccurrence = cooccurrence.tocsr()

    # Convert to PPMI (Positive Pointwise Mutual Information)
    print("Computing PPMI matrix...")
    total = cooccurrence.sum()
    row_sums = np.array(cooccurrence.sum(axis=1)).flatten()
    col_sums = np.array(cooccurrence.sum(axis=0)).flatten()

    # Avoid division by zero
    row_sums[row_sums == 0] = 1
    col_sums[col_sums == 0] = 1

    # PPMI = max(0, log(P(w,c) / P(w)*P(c)))
    # P(w,c) = count(w,c) / total
    # P(w) = sum_c count(w,c) / total
    # P(c) = sum_w count(w,c) / total
    ppmi = cooccurrence.copy().astype(np.float64)
    cx = ppmi.tocoo()
    for i, j, v in zip(cx.row, cx.col, cx.data):
        pmi = np.log2(v * total / (row_sums[i] * col_sums[j]) + 1e-10)
        ppmi[i, j] = max(0, pmi)

    # Truncated SVD to get dense embeddings
    actual_dim = min(dim, n - 1)  # SVD can't produce more dims than nodes-1
    print(f"Running Truncated SVD (dim={actual_dim})...")
    svd = TruncatedSVD(n_components=actual_dim, random_state=SEED)
    embeddings_matrix = svd.fit_transform(ppmi)

    # L2-normalize for cosine similarity
    embeddings_matrix = normalize(embeddings_matrix, norm='l2')

    # Pad if needed (when graph has fewer nodes than EMBEDDING_DIM)
    if actual_dim < dim:
        padding = np.zeros((n, dim - actual_dim), dtype=np.float32)
        embeddings_matrix = np.hstack([embeddings_matrix, padding])

    explained = svd.explained_variance_ratio_.sum()
    print(f"  SVD explained variance: {explained:.1%}")

    # Build {cui: embedding} dict
    embeddings = {}
    for node, idx in node_to_idx.items():
        embeddings[node] = embeddings_matrix[idx].astype(np.float32)

    print(f"Generated {dim}-dim embeddings for {len(embeddings)} nodes.")
    return embeddings


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    G = load_graph(GRAPH_PATH)
    walks, nodes = generate_walks(G)
    embeddings = walks_to_embeddings(walks, nodes)

    # Save embeddings dict
    with open(OUTPUT_EMB, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"✓ Saved embeddings → {OUTPUT_EMB}")

    # Save ordered CUI list (row order for FAISS index)
    cui_list = list(embeddings.keys())
    with open(OUTPUT_MAP, "w") as f:
        json.dump(cui_list, f, indent=2)
    print(f"✓ Saved CUI index map → {OUTPUT_MAP}")

    # Quick sanity print
    sample_cui = cui_list[0]
    print(f"\nSample: {sample_cui} → shape {embeddings[sample_cui].shape}, "
          f"first 5 values: {embeddings[sample_cui][:5]}")

    # Show top-3 similar for a few concepts
    from sklearn.metrics.pairwise import cosine_similarity
    matrix = np.stack([embeddings[c] for c in cui_list])
    print(f"\n── Similarity Smoke Test ──")
    test_cuis = cui_list[:5]
    for cui in test_cuis:
        idx = cui_list.index(cui)
        sims = cosine_similarity(matrix[idx:idx+1], matrix)[0]
        top_indices = np.argsort(sims)[::-1][1:4]  # top 3 excluding self
        name = G.nodes[cui].get("name", cui)
        neighbors_str = ", ".join(
            f"{G.nodes[cui_list[i]].get('name', cui_list[i])} ({sims[i]:.3f})"
            for i in top_indices
        )
        print(f"  {name:30s} → {neighbors_str}")


if __name__ == "__main__":
    main()
