"""Tier 1: build the Naive RAG index with LlamaIndex and FAISS."""

import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import faiss
import llama_index.core


_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from src.embedder import DashScopeEmbedder
from src.utils import Config
sys.path.insert(0, HERE)
from corpus_util import load_corpus, CORPUS   # noqa
OUT_DIR = os.environ.get("BAIJIU_OUT_DIR") or "./baseindex/llamaindex"  
CONFIG_PATH = os.path.join(REPO, "config.yaml")

CHUNK_SIZE = 1024      
CHUNK_OVERLAP = 200    


def pct(xs, p):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def main() -> int:
    t0 = time.time()
    config = Config.from_yaml(CONFIG_PATH)

    pages, corpus_meta, corpus_hash = load_corpus()
    print(f"[llamaindex] 语料 {len(pages)} 页")

    
    docs = [Document(text=p["text"],
                     metadata={"page_id": p["page_id"], "page_type": p["page_type"],
                               "title": p["title"]})
            for p in pages]

    
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(docs, show_progress=False)
    print(f"[llamaindex] chunk 数: {len(nodes)}（SentenceSplitter 默认 {CHUNK_SIZE}/{CHUNK_OVERLAP}）")

    chunk_rows = []
    for n in nodes:
        pid = n.metadata.get("page_id", "")
        text = n.get_content()
        chunk_rows.append({"node_id": n.node_id, "page_id": pid,
                           "page_type": n.metadata.get("page_type", ""),
                           "title": n.metadata.get("title", ""), "text": text})

    char_counts = [len(r["text"]) for r in chunk_rows]
    print(f"[llamaindex] chunk 字符数 P50/P90/max = "
          f"{pct(char_counts,.5)}/{pct(char_counts,.9)}/{max(char_counts)}")
    cov = len({r['page_id'] for r in chunk_rows}) / len(pages)
    print(f"[llamaindex] page_id 覆盖: {cov:.3%}（{len({r['page_id'] for r in chunk_rows})}/{len(pages)}）")

    
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "",
    )
    texts = [r["text"] for r in chunk_rows]
    t_emb = time.time()
    vecs = np.array(embedder.encode_batch(texts, batch_size=6), dtype="float32")
    print(f"[llamaindex] embedding 完成: {vecs.shape}，耗时 {time.time()-t_emb:.0f}s")

    
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    print(f"[llamaindex] FAISS IndexFlatIP: {index.ntotal} 向量，维度 {index.d}")

    
    smoke = []
    for p in pages[:3]:
        
        
        cand = [l.strip(" #|\t") for l in p["text"].split("\n")]
        q = (next((l for l in cand if len(l) >= 8), "") or p["page_id"])[:40]
        qv = embedder.encode(q)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32").reshape(1, -1)
        _, idx = index.search(qv, 3)
        top = [chunk_rows[i]["page_id"] for i in idx[0]]
        smoke.append({"query_head": q, "top3_pages": top, "self_hit": p["page_id"] in top})
        print(f"[llamaindex] 冒烟 {p['page_id'][:28]}… → self_hit={p['page_id'] in top}")

    
    os.makedirs(OUT_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(OUT_DIR, "index.faiss"))
    with io.open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in chunk_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "tier": "llamaindex",
        "implementation": "LlamaIndex VectorStoreIndex 等价物（SentenceSplitter + FAISS 手写落盘）",
        "framework": {"llama-index-core": llama_index.core.__version__,
                      "faiss": getattr(faiss, "__version__", "unknown")},
        "corpus": os.path.relpath(CORPUS, REPO).replace("\\", "/"),
        "corpus_hash": corpus_hash,
        "n_pages": len(pages),
        "n_chunks": len(chunk_rows),
        "page_id_coverage": round(cov, 6),
        "splitter": {"name": "SentenceSplitter", "chunk_size": CHUNK_SIZE,
                     "chunk_overlap": CHUNK_OVERLAP, "note": "全默认，未调参"},
        "chunk_chars_p50": pct(char_counts, .5), "chunk_chars_p90": pct(char_counts, .9),
        "chunk_chars_max": max(char_counts),
        "embedding_model": config.embedding.model,
        "embedding_dim": config.embedding.dimension,
        "normalized": True,
        "index_type": "FAISS IndexFlatIP on L2-normalized vectors (≡ cosine)",
        "top_k": 10,
        "deviations": [
            "显式 L2 归一化：src/embedder.py 的 normalize 形参未被使用，若不归一化则 IP 与 cosine 不等价",
            "未做 Small-to-Large 展开 / 重排 / 加权 / 拒答 / 图谱扩展（均为 ours 的组件）",
        ],
        "smoke_self_retrieval": smoke,
        "build_seconds": round(time.time() - t0, 1),
    }
    with io.open(os.path.join(OUT_DIR, "build_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[llamaindex] 已写 {OUT_DIR}/index.faiss  chunks.jsonl  build_report.json")
    print(f"[llamaindex] 耗时 {report['build_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
