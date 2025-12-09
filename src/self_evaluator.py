"""
自评模块（轻量替代）：使用 sentence-transformers 计算 context vs answer 的余弦相似度并归一化为 0..1。
"""
from sentence_transformers import SentenceTransformer
import numpy as np

class SelfEvaluator:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)

    def score(self, query: str, hits: list, answer: str):
        context = query + " " + " ".join([h["text"] for h in hits])
        emb_ctx = self.encoder.encode([context], convert_to_numpy=True, normalize_embeddings=True)
        emb_ans = self.encoder.encode([answer], convert_to_numpy=True, normalize_embeddings=True)
        sim = float(np.dot(emb_ctx[0], emb_ans[0]))
        score = max(0.0, min(1.0, (sim + 1) / 2.0))
        return score
