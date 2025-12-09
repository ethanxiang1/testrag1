"""
实现 3.3 节的筛选与聚合逻辑：adjusted distance, threshold filter, per-source top-K, global top-K。
"""
from typing import List, Dict, Any
def select_final_hits(all_results: Dict[str, List[List[Dict]]], weights: Dict[str,float], config, per_source_topk:int, final_topk:int):
    qnum = len(next(iter(all_results.values())))
    final_per_query = []
    for qi in range(qnum):
        pool = []
        for src in config["dataset"]["sources"]:
            name = src["name"]
            src_threshold = src.get("threshold", 1.0)
            src_hits = all_results[name][qi]
            wk = weights.get(name, 1.0)
            filtered = []
            for h in src_hits:
                adj = wk * h["dist"]
                if adj <= src_threshold:
                    filtered.append({**h, "source": name, "adj_dist": adj})
            filtered_sorted = sorted(filtered, key=lambda x: x["adj_dist"])[:per_source_topk]
            for f in filtered_sorted:
                pool.append(f)
        pool_sorted = sorted(pool, key=lambda x: x["adj_dist"])
        final_per_query.append(pool_sorted[:final_topk])
    return final_per_query
