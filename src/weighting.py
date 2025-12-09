"""
基于论文描述的规则式动态权重分配（domain-knowledge-based dynamic weighting）。
"""
import re
from typing import Dict
def compute_weights(query: str, config) -> Dict[str, float]:
    q = query.lower()
    defaults = config["weighting"]["defaults"]
    weights = defaults.copy()
    if re.search(r"\b([A-Z]{1,3}\d{1,4}|sku[: ]?[A-Z0-9\-]+)\b", query, re.I):
        if "product_manuals" in weights:
            weights["product_manuals"] = float(config["weighting"].get("sku_boost", 2.0))
    if re.search(r"\berror\b|\berror code\b|\bE\d{1,4}\b", q, re.I):
        if "troubleshooting" in weights:
            weights["troubleshooting"] = float(config["weighting"].get("errorcode_boost", 1.6))
    if q.strip().startswith("how to") or q.strip().startswith("how do"):
        if "faqs" in weights:
            weights["faqs"] = max(weights["faqs"], float(config["weighting"].get("howto_boost", 1.2)))
    return weights
