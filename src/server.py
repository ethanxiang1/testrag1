"""
FastAPI 服务：接收 query，执行检索->加权->选择->生成->自评 的流程，返回最终回答及中间结果。
"""
from fastapi import FastAPI
from pydantic import BaseModel
import yaml
from src.retriever import MultiIndexRetriever
from src.weighting import compute_weights
from src.selector import select_final_hits
from src.generator import Generator
from src.self_evaluator import SelfEvaluator

app = FastAPI()
cfg = yaml.safe_load(open("configs/experiment.yaml"))
retriever = MultiIndexRetriever(cfg)
generator = Generator(cfg["model"]["generator_model"], device=cfg["generation"]["device"], max_input_len=cfg["model"]["generator_max_input_length"], max_target_len=cfg["model"]["generator_max_target_length"], fp16=cfg["generation"].get("fp16", False))
evaluator = SelfEvaluator(cfg["model"]["retriever_encoder"])

class QueryIn(BaseModel):
    query: str

@app.post("/query")
def handle_query(qin: QueryIn):
    query = qin.query
    per_source_topk = cfg["retrieval"].get("per_source_topk", 8)
    all_results, q_embs = retriever.query([query], per_source_topk=per_source_topk)
    weights = compute_weights(query, cfg)
    final_hits_per_query = select_final_hits(all_results, weights, cfg, per_source_topk=per_source_topk, final_topk=cfg["retrieval"]["final_topk"])
    final_hits = final_hits_per_query[0]
    input_text = generator.build_input(query, final_hits)
    gen = generator.generate([input_text], num_beams=cfg["generation"].get("num_beams",4), max_new_tokens=cfg["generation"].get("generator_max_target_length",128))[0]
    score = evaluator.score(query, final_hits, gen)
    accept = score >= cfg["evaluation"]["self_eval_threshold"]
    return {
        "query": query,
        "weights": weights,
        "final_hits": final_hits,
        "generated": gen,
        "self_eval_score": score,
        "accepted": accept
    }
