"""Tier 0: build the page-level BM25 index."""

import hashlib
import io
import json
import os
import pickle
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

import jieba
from rank_bm25 import BM25Okapi

sys.path.insert(0, HERE)
from corpus_util import load_corpus, CORPUS   # noqa

OUT_DIR = os.environ.get("BAIJIU_OUT_DIR") or "./baseindex/bm25"  

TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")   


def tokenize(text: str) -> list[str]:
    
    toks = []
    for t in jieba.cut(text, cut_all=False):
        t = t.strip().lower()
        if not t or not TOKEN_RE.search(t):
            continue
        toks.append(t)
    return toks


def pct(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def main() -> int:
    t0 = time.time()
    pages, corpus_meta, corpus_hash = load_corpus()
    print(f"[bm25] 语料: {len(pages)} 页")

    page_ids, char_counts, tok_lens, tokenized = [], [], [], []
    for p in pages:
        toks = tokenize(p["text"])
        if not toks:
            print(f"[bm25] !! {p['page_id']} 分词后为空，跳过")
            continue
        page_ids.append(p["page_id"])
        char_counts.append(len(p["text"]))
        tok_lens.append(len(toks))
        tokenized.append(toks)

    print(f"[bm25] 入库文档: {len(page_ids)}")
    print(f"[bm25] 页字符数 P50/P90/max = {pct(char_counts,.5)}/{pct(char_counts,.9)}/{max(char_counts)}")
    print(f"[bm25] 页词数   P50/P90/max = {pct(tok_lens,.5)}/{pct(tok_lens,.9)}/{max(tok_lens)}")
    total_tokens = sum(tok_lens)
    vocab = len({t for toks in tokenized for t in toks})
    print(f"[bm25] 总词次 {total_tokens}，词表 {vocab}")

    bm25 = BM25Okapi(tokenized)   

    
    smoke = []
    for pid, toks in list(zip(page_ids, tokenized))[:3]:
        q = [t for t in toks[:8]]
        top = bm25.get_top_n(q, page_ids, n=3)
        smoke.append({"query_terms": q, "top3": top, "self_hit": pid in top})
        print(f"[bm25] 冒烟 {pid[:32]}… → top3={[t.split('/')[-1] for t in top]} self_hit={pid in top}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with io.open(os.path.join(OUT_DIR, "pages.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for p in pages:
            f.write(json.dumps({"page_id": p["page_id"], "page_type": p["page_type"],
                                "title": p["title"], "text": p["text"]}, ensure_ascii=False) + "\n")

    with open(os.path.join(OUT_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump({"page_ids": page_ids, "tokenized": tokenized,
                     "corpus_hash": corpus_hash, "k1": 1.5, "b": 0.75}, f)

    report = {
        "tier": "bm25",
        "implementation": "page-level BM25Okapi over jieba tokens",
        "framework": {"rank_bm25": getattr(__import__("rank_bm25"), "__version__", "unknown"),
                      "jieba": getattr(jieba, "__version__", "unknown")},
        "corpus": os.path.relpath(CORPUS, REPO).replace("\\", "/"),
        "corpus_hash": corpus_hash,
        "n_pages": len(pages),
        "n_docs": len(page_ids),
        "unit": "page",
        "tokenizer": "jieba.cut(精确模式) → lower → 丢纯标点；**无停用词过滤**",
        "params": {"k1": 1.5, "b": 0.75},
        "total_tokens": total_tokens,
        "vocab_size": vocab,
        "page_chars_p50": pct(char_counts, .5), "page_chars_p90": pct(char_counts, .9),
        "page_chars_max": max(char_counts),
        "page_tokens_p50": pct(tok_lens, .5), "page_tokens_p90": pct(tok_lens, .9),
        "top_k": 10,
        "embedding_used": False,
        "embed_api_calls": 0,
        "smoke_self_retrieval": smoke,
        "deviations": ["未做停用词过滤（BM25 的 IDF 已抑制高频词；避免引入自定词表）"],
        "build_seconds": round(time.time() - t0, 2),
    }
    with io.open(os.path.join(OUT_DIR, "build_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[bm25] 已写 {OUT_DIR}/pages.jsonl  bm25.pkl  build_report.json")
    print(f"[bm25] 耗时 {report['build_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
