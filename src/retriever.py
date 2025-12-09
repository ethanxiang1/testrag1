"""
Multi-index retriever：对每个 source 单独查询 FAISS index，返回原始距离/相似度（以 distance 形式：越小越相关）。
"""
import yaml, os, pickle, numpy as np, faiss
from typing import List, Dict
from sentence_transformers import SentenceTransformer

class MultiIndexRetriever:
    def __init__(self, config):
        self.config = config
        self.index_dir = config["retrieval"]["faiss_index_dir"]
        self.normalize = config["retrieval"].get("normalize_embeddings", True)
        self.encoder = SentenceTransformer(config["model"]["retriever_encoder"])
        self.emb_dim = config["model"]["embedding_dim"]
        self.indices = {}
        self.metas = {}
        for src in config["dataset"]["sources"]:
            name = src["name"]
            idx_path = os.path.join(self.index_dir, f"{name}.index")
            meta_path = os.path.join(self.index_dir, f"{name}.meta.pkl")
            self.indices[name] = faiss.read_index(idx_path)
            with open(meta_path, "rb") as f:
                self.metas[name] = pickle.load(f)
        print(f"Loaded indices: {list(self.indices.keys())}")

    def embed_query(self, queries: List[str]):
        embs = self.encoder.encode(queries, convert_to_numpy=True, show_progress_bar=False)
        return embs.astype("float32")

    def query(self, queries: List[str], per_source_topk=8):
        q_embs = self.embed_query(queries)
        all_results = {}
        for src in self.config["dataset"]["sources"]:
            name = src["name"]
            index = self.indices[name]
            D, I = index.search(q_embs, per_source_topk)
            if self.normalize:
                distances = 1.0 - D
            else:
                distances = D
            results_for_src = []
            for qi in range(len(queries)):
                hits = []
                for rank, idx in enumerate(I[qi]):
                    if idx < 0: continue
                    pid = self.metas[name]["ids"][idx]
                    text = self.metas[name]["texts"][idx]
                    dist = float(distances[qi][rank])
                    hits.append({"id": pid, "text": text, "dist": dist, "index": idx})
                results_for_src.append(hits)
            all_results[name] = results_for_src
        return all_results, q_embs
