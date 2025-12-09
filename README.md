# Weighted Retrieval-Augmented Generation  Reproducibility Template
?Agentic AI-Driven Technical Troubleshooting for Enterprise Systems??壨? FAISS  + ? +  + ? +  + 

?
- 语言：Python 3.10+
- 框架：PyTorch, Hugging Face Transformers, sentence-transformers, FAISS
- 推荐环境（本地调试）：单卡 RTX 4070 (12GB)  默认模型为 flan-t5-small / all-MiniLM-L6-v2
- 大规模复现（论文级）：需要多卡 A100 或远程 API（LLaMA-70B）

主要目录：
- configs/: experiment.yaml（超参）
- data/: 放置 corpus（分 source 的 JSONL）和 queries（train/val/test）
- src/: 代码实现（indexer, retriever, weighting, selector, generator, evaluator, server）
- scripts/: 运行脚本

快速开始（本地演练）：
1. 创建环境并安装依赖：
   conda create -n wrag python=3.10 -y
   conda activate wrag
   pip install -r requirements.txt

2. 准备数据（示例脚本会生成小型示例数据）：
   python -m src.prepare_demo_data

3. 构建多个 source 的 FAISS 索引：
   bash scripts/run.sh build_index

4. 运行推理服务（FastAPI 示例）：
   bash scripts/run.sh serve

5. 测试一个 query：
   curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query":"How to fix error code E100?"}'

说明：
- 若要严格按照论文复现，请在 configs/experiment.yaml 中把模型与 index 参数改为论文指定值，并在云端运行大模型（LLaMA-70B）。
