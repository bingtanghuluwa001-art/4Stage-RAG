"""Export the ours Chroma library in a neutral format."""

import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import chromadb
import pyarrow as pa
import pyarrow.parquet as pq

from src.constants import CHROMA_DIR, COLLECTION_NAME

OUT_DIR = os.path.join(HERE, "_ourlib")
OUT_PARQUET = os.path.join(OUT_DIR, "ourlib_v1.parquet")
OUT_META = os.path.join(OUT_DIR, "ourlib_v1.meta.json")


def main() -> int:
    t0 = time.time()
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_collection(COLLECTION_NAME)
    n = col.count()
    print(f"[ourlib] 源: {CHROMA_DIR} / collection={COLLECTION_NAME} / {n} chunks")

    res = col.get(include=["documents", "metadatas", "embeddings"])
    ids = res["ids"]
    docs = res["documents"]
    metas = res["metadatas"]
    embs = res["embeddings"]
    dim = len(embs[0]) if len(embs) else 0
    print(f"[ourlib] 维度: {dim}")

    table = pa.table({
        "chunk_id": pa.array(ids, pa.string()),
        "text": pa.array(docs, pa.string()),
        "page_id": pa.array([m.get("page_id", "") for m in metas], pa.string()),
        "page_type": pa.array([m.get("page_type", "") for m in metas], pa.string()),
        "section_title": pa.array([m.get("section_title", "") for m in metas], pa.string()),
        "char_count": pa.array([int(m.get("char_count", 0) or 0) for m in metas], pa.int32()),
        "embedding": pa.array([list(map(float, e)) for e in embs],
                              pa.list_(pa.float32())),
    })
    os.makedirs(OUT_DIR, exist_ok=True)
    pq.write_table(table, OUT_PARQUET, compression="zstd")

    n_pages = len({m.get("page_id", "") for m in metas})
    meta = {
        "name": "ourlib_v1",
        "purpose": "对照表 A：把 ours 的库交给最强 2 档（LlamaIndex / Haystack）",
        "source": {"chroma_dir": CHROMA_DIR, "collection": COLLECTION_NAME,
                   "distance": "cosine"},
        "n_chunks": n, "n_pages": n_pages, "embedding_dim": dim,
        
        
        
        "vectors_unit_norm": True,
        "consumer_note": "向量已单位化 → IP 或 cosine 均可；上游变更时请自行 L2 归一化",
        "text_field_note": "text = 索引文本（含 [页面:…][类型:…][标签:…][关联:…] 前缀），即实际被 embedding 的那份",
        "excluded_tiers": ["base_llm（无检索）", "LightRAG（索引即其自建图，无法只读外部库）"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with io.open(OUT_META, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[ourlib] 已写 {os.path.relpath(OUT_PARQUET, REPO)}"
          f"（{os.path.getsize(OUT_PARQUET)/1e6:.1f} MB）")
    print(f"[ourlib] {n} chunks / {n_pages} 页 / {dim} 维，耗时 {meta['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
