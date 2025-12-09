"""
为每个数据源分别构建 FAISS 索引并保存 embeddings 文本映射。
"""
import argparse, os, pickle, yaml
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from src.utils import read_jsonl

def build_indices(config):
    encoder_name = config["model"]["retriever_encoder"]
    emb_dim = config["model"]["embedding_dim"]
    index_dir = config["retrieval"]["faiss_index_dir"]
    normalize = config["retrieval"].get("normalize_embeddings", True)
    os.makedirs(index_dir, exist_ok=True)

    encoder = SentenceTransformer(encoder_name)
    for src in config["dataset"]["sources"]:
        name = src["name"]
        path = src["path"]
        ids = []
        texts = []
        for item in read_jsonl(path):
            ids.append(item["id"])
            texts.append(item["text"])
        print(f"[Indexing] source={name} size={len(texts)} encoder={encoder_name}")

        embeddings = encoder.encode(texts, batch_size=64, show_progress_bar=True)
        embeddings = np.array(embeddings).astype("float32")
        if normalize:
            faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(emb_dim) if normalize else faiss.IndexFlatL2(emb_dim)
        index.add(embeddings)
        idx_path = os.path.join(index_dir, f"{name}.index")
        faiss.write_index(index, idx_path)
        meta = {"ids": ids, "texts": texts}
        with open(os.path.join(index_dir, f"{name}.meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
        print(f"Saved index: {idx_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    build_indices(cfg)

if __name__ == "__main__":
    main()
