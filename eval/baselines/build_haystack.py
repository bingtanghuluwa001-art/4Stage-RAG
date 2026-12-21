"""Tier 2: build the Advanced RAG index with Haystack and Chroma."""

import io
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np
import chromadb
import haystack
from haystack import Document
from haystack.components.preprocessors import DocumentSplitter

from src.embedder import DashScopeEmbedder
from src.utils import Config
sys.path.insert(0, HERE)
from corpus_util import load_corpus, CORPUS   # noqa
OUT_DIR = os.environ.get("BAIJIU_OUT_DIR") or "./baseindex/haystack"  
CHROMA_DIR = os.path.join(OUT_DIR, "chroma")
COLLECTION = "haystack_corpus"
CONFIG_PATH = os.path.join(REPO, "config.yaml")


SPLIT_BY = "passage"
SPLIT_LENGTH = 10
SPLIT_OVERLAP = 0


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else 0


def calibrate(docs: list[Document]) -> list[dict]:
    
    sample = docs
    rows = []
    for sb, sl in [("word", 200), ("passage", 8), ("passage", 10),
                   ("passage", 12), ("passage", 16)]:
        try:
            out = DocumentSplitter(split_by=sb, split_length=sl,
                                   split_overlap=0).run(documents=sample)["documents"]
            cs = [len(d.content) for d in out]
            rows.append({"split_by": sb, "split_length": sl, "n_chunks": len(cs),
                         "p50": int(statistics.median(cs)), "p90": pct(cs, .9),
                         "max": max(cs), "distance_to_tier1_p50": abs(int(statistics.median(cs)) - 904)})
        except Exception as e:
            rows.append({"split_by": sb, "split_length": sl,
                         "error": f"{type(e).__name__}: {str(e)[:120]}"})
    return rows


def main() -> int:
    t0 = time.time()
    config = Config.from_yaml(CONFIG_PATH)

    pages, corpus_meta, corpus_hash = load_corpus()
    print(f"[haystack] 语料 {len(pages)} 页")

    docs = [Document(content=p["text"],
                     meta={"page_id": p["page_id"], "page_type": p["page_type"],
                           "title": p["title"]})
            for p in pages]

    print("[haystack] 切块标定（20 页小样）…")
    calib = calibrate(docs)
    for r in calib:
        if "error" in r:
            print(f"[haystack]   {r['split_by']}/{r['split_length']}: {r['error'][:60]}")
        else:
            print(f"[haystack]   {r['split_by']}/{r['split_length']}: chunks={r['n_chunks']} "
                  f"P50={r['p50']} 距档1={r['distance_to_tier1_p50']}")

    splitter = DocumentSplitter(split_by=SPLIT_BY, split_length=SPLIT_LENGTH,
                                split_overlap=SPLIT_OVERLAP)
    chunks = splitter.run(documents=docs)["documents"]
    print(f"[haystack] 切块: {len(chunks)}（{SPLIT_BY}/{SPLIT_LENGTH}/{SPLIT_OVERLAP}）")

    rows = [{"node_id": d.id, "page_id": d.meta.get("page_id", ""),
             "page_type": d.meta.get("page_type", ""), "title": d.meta.get("title", ""),
             "text": d.content} for d in chunks]
    char_counts = [len(r["text"]) for r in rows]
    cov = len({r["page_id"] for r in rows}) / len(pages)
    print(f"[haystack] chunk 字符 P50/P90/max = {pct(char_counts,.5)}/{pct(char_counts,.9)}/{max(char_counts)}")
    print(f"[haystack] page_id 覆盖: {cov:.3%}")

    
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "",
    )
    t_emb = time.time()
    vecs = np.array(embedder.encode_batch([r["text"] for r in rows], batch_size=6), dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms
    print(f"[haystack] embedding 完成 {vecs.shape}，耗时 {time.time()-t_emb:.0f}s")

    
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
        print(f"[haystack] 已删除同名旧 collection（重建）")
    except Exception:
        pass
    col = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine",
                  "embedding_model": config.embedding.model,
                  "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
        embedding_function=None,   
    )
    B = 100
    for s in range(0, len(rows), B):
        sl = rows[s:s + B]
        col.add(ids=[r["node_id"] for r in sl], documents=[r["text"] for r in sl],
                metadatas=[{"page_id": r["page_id"], "page_type": r["page_type"],
                            "title": r["title"]} for r in sl],
                embeddings=vecs[s:s + B].tolist())
    print(f"[haystack] Chroma 写入完成: {col.count()} 条（{CHROMA_DIR}）")

    
    smoke = []
    for p in pages[:3]:
        cand = [l.strip(" #|\t") for l in p["text"].split("\n")]
        q = (next((l for l in cand if len(l) >= 8), "") or p["page_id"])[:40]
        qv = embedder.encode(q)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32").tolist()
        res = col.query(query_embeddings=[qv], n_results=3)
        top = [m["page_id"] for m in res["metadatas"][0]]
        smoke.append({"query_head": q, "top3_pages": top, "self_hit": p["page_id"] in top})
        print(f"[haystack] 冒烟 {p['page_id'][:28]}… → self_hit={p['page_id'] in top}")

    with io.open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "tier": "haystack",
        "implementation": "Haystack DocumentSplitter + Chroma（HyDE/Multi-Query/RRF 属查询期，建库不涉及）",
        "framework": {"haystack": haystack.__version__, "chromadb": chromadb.__version__},
        "corpus": os.path.relpath(CORPUS, REPO).replace("\\", "/"),
        "corpus_hash": corpus_hash,
        "n_pages": len(pages), "n_chunks": len(rows),
        "page_id_coverage": round(cov, 6),
        "splitter": {"split_by": SPLIT_BY, "split_length": SPLIT_LENGTH,
                     "split_overlap": SPLIT_OVERLAP,
                     "haystack_default": "word / 200（中文不可用）",
                     "calibration": calib},
        "chunk_chars_p50": pct(char_counts, .5), "chunk_chars_p90": pct(char_counts, .9),
        "chunk_chars_max": max(char_counts),
        "embedding_model": config.embedding.model, "embedding_dim": config.embedding.dimension,
        "normalized": True,
        "vector_store": {"type": "chromadb", "persist_path": CHROMA_DIR,
                         "collection": COLLECTION, "distance": "cosine", "count": col.count()},
        "top_k": 10,
        "deviations": [
            "切块偏离 Haystack 默认：word→passage/16（默认对中文不可用；标定表见报告 calibration）",
            "向量显式写入：ChromaDocumentStore 走内部 embedding_function，而 v2 §2.2 要求全档统一 DashScope embedding",
            "未做 Small-to-Large 展开 / 重排 / 加权 / 拒答 / 图谱扩展（均为 ours 的组件）",
        ],
        "smoke_self_retrieval": smoke,
        "build_seconds": round(time.time() - t0, 1),
    }
    with io.open(os.path.join(OUT_DIR, "build_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[haystack] 已写 {OUT_DIR}/（chroma/ chunks.jsonl build_report.json）")
    print(f"[haystack] 耗时 {report['build_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
