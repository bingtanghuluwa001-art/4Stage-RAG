"""Shared corpus loader and integrity verification."""

import hashlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))



CORPUS = os.environ.get("BAIJIU_CORPUS") or os.path.join(HERE, "_corpus", "corpus_v1.jsonl")
META = os.environ.get("BAIJIU_CORPUS_META") or os.path.join(HERE, "_corpus", "corpus_v1.meta.json")


def content_hash(rows: list[dict]) -> str:
    
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["page_id"]):
        h.update(r["page_id"].encode("utf-8")); h.update(b"\x00")
        h.update(r["text"].encode("utf-8")); h.update(b"\x00")
    return "sha256:" + h.hexdigest()


def load_corpus(verbose: bool = True) -> tuple[list[dict], dict, str]:
    
    if not os.path.exists(CORPUS) or not os.path.exists(META):
        raise RuntimeError(f"语料缺失：先跑 eval/baselines/export_corpus.py（{CORPUS}）")

    rows = []
    with io.open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    meta = json.load(io.open(META, encoding="utf-8"))

    h = content_hash(rows)
    if h != meta.get("content_hash"):
        raise RuntimeError(
            f"语料指纹不符！\n  当前 {h}\n  meta {meta.get('content_hash')}\n"
            f"  语料被改过？请重跑 export_corpus.py 并确认版本号 +1")
    if len(rows) != meta.get("n_pages"):
        raise RuntimeError(f"页数不符：{len(rows)} vs meta {meta.get('n_pages')}")

    if verbose:
        print(f"[corpus] {len(rows)} 页 / {meta['total_chars']} 字符 / {h[:26]}… ✅ 指纹一致")
    return rows, meta, h
