"""
产生小型示例数据以便快速调试。
每个 source 的 jsonl 格式： {"id": "...", "text": "..."}
"""
import os, random
from src.utils import write_jsonl
def main():
    os.makedirs("data/sources", exist_ok=True)
    # product_manuals: 50
    pm = [{"id": f"pm{i}", "text": f"Product manual content about SKU A{i%10} and troubleshooting step {i}."} for i in range(50)]
    faqs = [{"id": f"faq{i}", "text": f"FAQ: how to fix common issue {i}?"} for i in range(200)]
    tr = [{"id": f"tr{i}", "text": f"Troubleshooting guide for error code E{i%5} with steps."} for i in range(200)]
    kb = [{"id": f"kb{i}", "text": f"Internal KB note {i} about configuration and best practice."} for i in range(200)]
    write_jsonl("data/sources/product_manuals.jsonl", pm)
    write_jsonl("data/sources/faqs.jsonl", faqs)
    write_jsonl("data/sources/troubleshooting.jsonl", tr)
    write_jsonl("data/sources/internal_kb.jsonl", kb)
    print("示例数据已生成：data/sources/")
if __name__ == "__main__":
    main()
