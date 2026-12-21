"""RRF sparse-weight sweep experiment."""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))


env_file = PROJECT_DIR / ".env"
if env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        pass

import chromadb
import yaml

from src.utils import Config
from src.embedder import DashScopeEmbedder
from src.graph_store import GraphStore
from src.retriever import HybridRetriever
from src.constants import COLLECTION_NAME, CHROMA_DIR, GRAPH_FILE, META_FILE
from eval.eval_retrieval import evaluate, aggregate

GOLDEN_SET = PROJECT_DIR / "eval" / "golden_set.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="0.3,0.5,0.7,1.0")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    weights = [float(w) for w in args.weights.split(",")]

    config = Config.from_yaml("config.yaml")
    config.rerank.strategy = "heuristic"  
    questions = yaml.safe_load(GOLDEN_SET.read_text(encoding="utf-8"))

    client = chromadb.PersistentClient(path=str(PROJECT_DIR / CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    graph = GraphStore.load(str(PROJECT_DIR / "data" / GRAPH_FILE))
    with open(PROJECT_DIR / "data" / META_FILE, "rb") as f:
        page_meta = pickle.load(f)
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
    )

    results = []
    for w in weights:
        config.retrieval.rrf_sparse_weight = w
        retriever = HybridRetriever(config, collection, graph, page_meta, embedder)
        retriever.build_bm25_index()
        rows = evaluate(questions, retriever, args.top_k)
        summary = aggregate(rows, args.top_k)
        o = summary["overall"]
        print(f"w_s={w}: Recall@{args.top_k}={o[f'recall@{args.top_k}']}  "
              f"MRR={o['mrr']}  nDCG@10={o['ndcg@10']}")
        results.append({
            "sparse_weight": w,
            "top_k": args.top_k,
            "overall": o,
            "by_category": summary["by_category"],
        })

    out_path = PROJECT_DIR / "eval" / "results" / "sweep_weights.json"
    out_path.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
