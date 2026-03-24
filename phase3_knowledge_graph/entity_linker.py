
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


SAPBERT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
EMBED_DIM     = 768
DEFAULT_INDEX_DIR = Path("phase3_knowledge_graph/sapbert_faiss_index")



class EntityLinker:

    def __init__(self, model_name: str = SAPBERT_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model     = None
        self.index     = None
        self.cui_list: List[str] = []
        self.name_list: List[str] = []


    def _load_model(self):
        if self.model is None:
            import torch
            from transformers import AutoTokenizer, AutoModel
            logger.info("Loading SapBERT model: %s", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model     = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()

    def _encode(self, texts: List[str], batch_size: int = 128):
        import numpy as np
        import faiss
        import torch
        self._load_model()
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                output = self.model(**encoded)
                vecs = output.last_hidden_state[:, 0, :].cpu().numpy()
            all_vecs.append(vecs)
            if i % (batch_size * 10) == 0:
                logger.info("  Encoded %d / %d concepts", i, len(texts))

        vecs = np.vstack(all_vecs).astype("float32")
        faiss.normalize_L2(vecs)
        return vecs


    def build_index(
        self,
        cui_list: List[str],
        name_list: List[str],
        save_dir: Path = DEFAULT_INDEX_DIR,
        batch_size: int = 128,
    ):
        import faiss
        assert len(cui_list) == len(name_list), "CUI and name lists must be the same length"
        self.cui_list  = cui_list
        self.name_list = name_list

        logger.info("Encoding %d UMLS concepts with SapBERT …", len(name_list))
        vecs = self._encode(name_list, batch_size=batch_size)

        logger.info("Building FAISS IndexFlatIP (dim=%d) …", EMBED_DIM)
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(vecs)
        logger.info("Index built — %d vectors", self.index.ntotal)

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(save_dir / "umls.faiss"))
        with open(save_dir / "metadata.json", "w") as f:
            json.dump({"cuis": cui_list, "names": name_list}, f)
        logger.info("Index saved to %s", save_dir)

    def load_index(self, save_dir: Path = DEFAULT_INDEX_DIR):
        import faiss
        save_dir = Path(save_dir)
        logger.info("Loading FAISS index from %s …", save_dir)
        self.index = faiss.read_index(str(save_dir / "umls.faiss"))
        with open(save_dir / "metadata.json") as f:
            meta = json.load(f)
        self.cui_list  = meta["cuis"]
        self.name_list = meta["names"]
        logger.info("Loaded %d concepts from index", self.index.ntotal)

    def link(self, text: str, top_k: int = 1) -> List[Dict]:
        if self.index is None:
            raise RuntimeError("Index not loaded. Call build_index() or load_index() first.")
        vec = self._encode([text])
        scores, idxs = self.index.search(vec, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            results.append({
                "cui":   self.cui_list[idx],
                "name":  self.name_list[idx],
                "score": float(score),
            })
        return results

    def link_batch(self, texts: List[str], top_k: int = 1) -> List[List[Dict]]:
        if self.index is None:
            raise RuntimeError("Index not loaded.")
        vecs = self._encode(texts)
        scores_all, idxs_all = self.index.search(vecs, top_k)
        results = []
        for scores, idxs in zip(scores_all, idxs_all):
            row = [
                {"cui": self.cui_list[i], "name": self.name_list[i], "score": float(s)}
                for s, i in zip(scores, idxs)
            ]
            results.append(row)
        return results



if __name__ == "__main__":
    mock_cuis  = ["C0018681", "C0015967", "C0042029", "C0020740", "C0011849"]
    mock_names = ["Headache", "Fever", "Viral Infection", "Ibuprofen", "Diabetes Mellitus"]

    linker = EntityLinker()
    linker.build_index(mock_cuis, mock_names, save_dir=DEFAULT_INDEX_DIR)

    for query in ["bad headache", "high temperature", "pain reliever tablet"]:
        result = linker.link(query, top_k=2)
        print(f"\nQuery : {query!r}")
        for r in result:
            print(f"  -> CUI={r['cui']}  name={r['name']}  score={r['score']:.4f}")
