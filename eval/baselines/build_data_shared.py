"""Build the shared instance-layer data corpus retrieval product."""

import argparse
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.chdir(REPO)

_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np

from src.utils import Config
from src.embedder import DashScopeEmbedder

DATA_CORPUS = os.path.join(HERE, "_data", "data_v1.jsonl")
DATA_META = os.path.join(HERE, "_data", "data_v1.meta.json")
OUT_DIR = os.path.join(HERE, "_data")
DEFAULT_CACHE = os.path.join(REPO, "data", "embedding_cache_data.pkl")
CONFIG_PATH = os.path.join(REPO, "config.yaml")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--block", type=int, default=2000, help="每多少条落一次盘")
    args = ap.parse_args()

    t0 = time.time()
    config = Config.from_yaml(CONFIG_PATH)
    records = []
    with io.open(DATA_CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    meta = json.load(io.open(DATA_META, encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    print(f"[data_shared] 语料 {len(records)} 条 / {meta['content_hash'][:22]}…", flush=True)

    chunks = [{"node_id": r["doc_id"], "page_id": r["doc_id"], "source": r["source"],
               "text": r["text"]} for r in records]
    chars = [len(c["text"]) for c in chunks]
    print(f"[data_shared] 单位=一条记录，{len(chunks)} 条，"
          f"字符 P50/P90/max = {pct(chars,.5)}/{pct(chars,.9)}/{max(chars)}", flush=True)

    
    with io.open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    
    
    
    
    
    block_dir = os.path.join(OUT_DIR, "emb_blocks")
    os.makedirs(block_dir, exist_ok=True)
    plan_path = os.path.join(block_dir, "plan.json")
    n = len(chunks)
    n_blocks = (n + args.block - 1) // args.block
    plan = {"n_units": n, "corpus_hash": meta["content_hash"], "block": args.block}
    if os.path.exists(plan_path):
        old = json.load(io.open(plan_path, encoding="utf-8"))
        if old != plan:
            print(f"[data_shared] !! 断点与当前语料不符，拒绝续跑：\n  {old}\n  {plan}")
            return 2
    else:
        json.dump(plan, io.open(plan_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    done = [i for i in range(n_blocks)
            if os.path.exists(os.path.join(block_dir, f"block_{i:04d}.npy"))]
    print(f"[data_shared] 断点：{len(done)}/{n_blocks} 块已完成", flush=True)

    emb = DashScopeEmbedder(model_name=config.embedding.model,
                            dimension=config.embedding.dimension, cache_path=args.cache)
    t1 = time.time()
    for bi in range(n_blocks):
        bp = os.path.join(block_dir, f"block_{bi:04d}.npy")
        if os.path.exists(bp):
            continue
        s, e = bi * args.block, min((bi + 1) * args.block, n)
        v = np.array(emb.encode_batch([c["text"] for c in chunks[s:e]], batch_size=6),
                     dtype="float32")
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        np.save(bp, v / norms)
        print(f"[data_shared] 块 {bi+1}/{n_blocks}（{s}-{e}）已落盘，"
              f"累计 {time.time()-t1:.0f}s", flush=True)

    
    vecs = np.concatenate([np.load(os.path.join(block_dir, f"block_{i:04d}.npy"))
                           for i in range(n_blocks)])
    assert vecs.shape == (n, config.embedding.dimension), f"形状不对: {vecs.shape}"
    print(f"[data_shared] embedding {vecs.shape}，耗时 {time.time()-t1:.0f}s", flush=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), vecs)

    report = {
        "name": "data_shared",
        "corpus": os.path.relpath(DATA_CORPUS, REPO).replace("\\", "/"),
        "corpus_hash": meta["content_hash"],
        "n_units": len(chunks), "unit": "一条记录（记录本身就是自足行，无切块器）",
        "chunk_chars_p50": pct(chars, .5), "chunk_chars_p90": pct(chars, .9),
        "chunk_chars_max": max(chars),
        "embedding_model": config.embedding.model, "embedding_dim": config.embedding.dimension,
        "normalized": True,
        "shared_by": ["bm25", "llamaindex", "haystack"],
        "consequence": "档 1 与档 2 在 B 类上近乎相同（同向量同余弦）；B 行差异只剩 稀疏/稠密/结构化/无检索",
        "embedding_cache": os.path.relpath(args.cache, REPO).replace("\\", "/"),
        "build_seconds": round(time.time() - t0, 1),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with io.open(os.path.join(OUT_DIR, "build_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[data_shared] 已写 chunks.jsonl / embeddings.npy / build_report.json"
          f"，耗时 {report['build_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
