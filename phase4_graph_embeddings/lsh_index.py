"""
Phase 4 — Step 2: FAISS Embedding Index
-----------------------------------------
Builds and persists a FAISS IndexFlatIP (cosine similarity via L2-normalised
inner product) over the Node2Vec embeddings from metapath2vec.py.

Usage:
  python phase4_graph_embeddings/lsh_index.py   # build + save index
  
  from phase4_graph_embeddings.lsh_index import EmbeddingIndex
  idx = EmbeddingIndex.load("phase4_graph_embeddings/")
  results = idx.search("C0018681", top_k=5)
"""

import os
import json
import pickle
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    from sklearn.metrics.pairwise import cosine_similarity

EMB_PATH  = "spark_chatbot/phase4_graph_embeddings/node_embeddings.pkl"
MAP_PATH  = "spark_chatbot/phase4_graph_embeddings/index_cui_map.json"
IDX_PATH  = "spark_chatbot/phase4_graph_embeddings/embedding_index.faiss"
NODE_META = "spark_chatbot/phase3_knowledge_graph/knowledge_graph_nodes.csv"


class EmbeddingIndex:
    def __init__(self, index: faiss.Index, cui_list: list, dim: int, metadata: dict = None):
        self.index    = index
        self.cui_list = cui_list      # row i in FAISS → cui_list[i]
        self.dim      = dim
        # Optional: {cui: {name, type_l1, type_l2}} for enriched search results
        self.metadata = metadata or {}

    # ── Search ───────────────────────────────────────────────────────────────
    def search(self, query_cui: str, top_k: int = 5) -> list[dict]:
        """Return top_k most structurally similar CUIs (excluding self)."""
        if query_cui not in self.cui_list:
            return [{"error": f"CUI '{query_cui}' not found in index"}]

        row_idx = self.cui_list.index(query_cui)
        results = []

        if FAISS_AVAILABLE and not isinstance(self.index, dict):
            query_vec = self.index.reconstruct(row_idx).reshape(1, -1)
            faiss.normalize_L2(query_vec)
            scores, indices = self.index.search(query_vec, top_k + 1)
            for score, idx in zip(scores[0], indices[0]):
                if idx == row_idx:
                    continue
                cui = self.cui_list[idx]
                meta = self.metadata.get(cui, {})
                results.append({"cui": cui, "name": meta.get("name", cui),
                                 "type": meta.get("type_l1", "Unknown"), "score": float(round(score, 4))})
                if len(results) == top_k:
                    break
        else:
            # sklearn cosine similarity fallback
            matrix = self.index["matrix"]
            query_vec = matrix[row_idx].reshape(1, -1)
            sims = cosine_similarity(query_vec, matrix)[0]
            
            # Sort indices by score descending
            ranked_indices = np.argsort(sims)[::-1]
            
            for idx in ranked_indices:
                if idx == row_idx:
                    continue
                score = sims[idx]
                cui = self.cui_list[idx]
                meta = self.metadata.get(cui, {})
                results.append({"cui": cui, "name": meta.get("name", cui),
                                 "type": meta.get("type_l1", "Unknown"), "score": float(round(score, 4))})
                if len(results) == top_k:
                    break

        return results

    # ── Persist ──────────────────────────────────────────────────────────────
    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "embedding_index.faiss"))
        with open(os.path.join(directory, "index_cui_map.json"), "w") as f:
            json.dump(self.cui_list, f, indent=2)
        print(f"✓ FAISS index saved to {directory}")

    @classmethod
    def load(cls, directory: str) -> "EmbeddingIndex":
        idx_path = os.path.join(directory, "embedding_index.faiss")
        map_path = os.path.join(directory, "index_cui_map.json")
        index    = faiss.read_index(idx_path)
        with open(map_path) as f:
            cui_list = json.load(f)

        # Try to load node metadata for enriched results
        meta = {}
        meta_csv = NODE_META
        if os.path.exists(meta_csv):
            import csv
            with open(meta_csv, newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    meta[row["cui"]] = {"name": row.get("name",""), "type_l1": row.get("type_l1","")}

        dim = index.d
        print(f"✓ FAISS index loaded — {index.ntotal} vectors, dim={dim}")
        return cls(index, cui_list, dim, meta)


def build_index(emb_path: str = EMB_PATH, map_path: str = MAP_PATH) -> "EmbeddingIndex":
    """Build FAISS IndexFlatIP (or sklearn fallback) from saved embeddings dict."""
    with open(emb_path, "rb") as f:
        embeddings: dict = pickle.load(f)

    with open(map_path) as f:
        cui_list: list = json.load(f)

    dim = next(iter(embeddings.values())).shape[0]
    matrix = np.stack([embeddings[c] for c in cui_list], axis=0).astype("float32")

    if FAISS_AVAILABLE:
        # L2-normalise so IndexFlatIP gives cosine similarity
        matrix_normed = matrix.copy()
        faiss.normalize_L2(matrix_normed)
        index_with_reconstruct = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        index_with_reconstruct.add_with_ids(matrix_normed, np.arange(len(cui_list)).astype("int64"))
        print(f"✓ FAISS IndexFlatIP built — {index_with_reconstruct.ntotal} vectors, dim={dim}")
        index_obj = index_with_reconstruct
    else:
        print(f"[LOCAL FALLBACK] FAISS not available — using sklearn cosine similarity.")
        print(f"  (Install faiss-cpu on Colab for production speed)")
        index_obj = {"matrix": matrix, "type": "sklearn"}

    # Try to load node metadata
    meta = {}
    if os.path.exists(NODE_META):
        import csv
        with open(NODE_META, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                meta[row["cui"]] = {"name": row.get("name",""), "type_l1": row.get("type_l1","")}

    return EmbeddingIndex(index_obj, cui_list, dim, meta)


if __name__ == "__main__":
    if not os.path.exists(EMB_PATH):
        print(f"Error: {EMB_PATH} not found. Run metapath2vec.py first.")
        exit(1)

    idx = build_index()
    idx.save("phase4_graph_embeddings/")

    # Quick validation
    sample_cui = idx.cui_list[0]
    print(f"\nValidation — top-5 similar to '{sample_cui}':")
    results = idx.search(sample_cui, top_k=5)
    for r in results:
        print(f"  {r['cui']:12s}  {r['name']:30s}  score={r['score']}")
