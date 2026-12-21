"""Independent audit of the three baseline tiers."""

import io
import json
import os
import random
import re
import sys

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

CORPUS = os.path.join(HERE, "_corpus", "corpus_v1.jsonl")
CORPUS_META = os.path.join(HERE, "_corpus", "corpus_v1.meta.json")
BASEINDEX = "./baseindex"
AUDIT_CACHE = os.path.join(REPO, "data", "embedding_cache_audit.pkl")

findings: list[tuple[str, str, str]] = []   


VENV_LLAMAINDEX_PY = "python"


def note(level, where, msg):
    findings.append((level, where, msg))
    print(f"  [{level}] {where}: {msg}")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", s)


def probe_line(text: str) -> str:
    
    for l in text.split("\n"):
        l = l.strip(" #|*\t")
        if len(l) >= 12 and not set(l) <= set("|-: "):
            return l[:60]
    return text[:40]


def load_jsonl(p):
    rows = []
    with io.open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def faiss_probe(queries: list[dict]) -> int:
    
    rows = load_jsonl(os.path.join(BASEINDEX, "llamaindex", "chunks.jsonl"))
    import faiss
    import numpy as np

    idx = faiss.read_index(os.path.join(BASEINDEX, "llamaindex", "index.faiss"))
    vecs = idx.reconstruct_n(0, idx.ntotal)
    norms = np.linalg.norm(vecs, axis=1)

    from src.embedder import DashScopeEmbedder
    from src.utils import Config
    cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
    emb = DashScopeEmbedder(model_name=cfg.embedding.model,
                            dimension=cfg.embedding.dimension, cache_path=AUDIT_CACHE)
    rng = random.Random(20260913)
    probe = rng.sample(range(len(rows)), 5) if len(rows) >= 5 else list(range(len(rows)))
    cos = []
    for i in probe:
        fresh = emb.encode(rows[i]["text"])
        fresh = fresh / (np.linalg.norm(fresh) or 1.0)
        cos.append(round(float(np.dot(fresh, vecs[i])), 5))

    hits, details = 0, []
    for q in queries:
        qv = emb.encode(q["query"])
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32").reshape(1, -1)
        _, idxs = idx.search(qv, 3)
        top = [rows[i]["page_id"] for i in idxs[0]]
        ok = q["page_id"] in top
        hits += ok
        details.append({"page_id": q["page_id"], "top3": top, "hit": ok})

    print("AUDIT_JSON:" + json.dumps({
        "ntotal": idx.ntotal, "n_rows": len(rows), "dim": idx.d,
        "norm_mean": float(norms.mean()), "norm_min": float(norms.min()),
        "norm_max": float(norms.max()), "probe_idx": probe, "probe_cos": cos,
        "search_hits": hits, "search_n": len(queries), "search_details": details,
    }, ensure_ascii=False))
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--faiss-probe", action="store_true",
                    help="（内部用）只跑 FAISS 段，供主审计子进程调用")
    args, _ = ap.parse_known_args()
    if args.faiss_probe:
        qs = json.loads(sys.argv[-1]) if len(sys.argv) > 2 else []
        return faiss_probe(qs)

    corpus = {r["page_id"]: r for r in load_jsonl(CORPUS)}
    cmeta = json.load(io.open(CORPUS_META, encoding="utf-8"))
    
    import hashlib
    h = hashlib.sha256()
    for r in sorted(corpus.values(), key=lambda x: x["page_id"]):
        h.update(r["page_id"].encode()); h.update(b"\x00")
        h.update(r["text"].encode()); h.update(b"\x00")
    recomputed = "sha256:" + h.hexdigest()
    print(f"[审计] 语料重算 hash = {recomputed[:30]}…")
    if recomputed != cmeta["content_hash"]:
        note("✗", "corpus", "重算 hash 与 meta 不符 —— 语料被改过？")
    else:
        print("  ✅ 语料 hash 复算一致")

    corpus_norm = {pid: norm_text(r["text"]) for pid, r in corpus.items()}

    
    print("\n[审计] A/B. 文本与切块")
    tiers = {
        "bm25": os.path.join(BASEINDEX, "bm25", "pages.jsonl"),
        "llamaindex": os.path.join(BASEINDEX, "llamaindex", "chunks.jsonl"),
        "haystack": os.path.join(BASEINDEX, "haystack", "chunks.jsonl"),
    }
    loaded = {}
    for tier, path in tiers.items():
        rows = load_jsonl(path)
        loaded[tier] = rows
        empties = [r for r in rows if not r["text"].strip()]
        shorts = [r for r in rows if len(r["text"]) < 50]
        not_sub = 0
        for r in rows[:200]:                      
            pid = r["page_id"]
            if pid in corpus_norm and norm_text(r["text"]) not in corpus_norm[pid]:
                not_sub += 1
        print(f"  {tier}: {len(rows)} 条 | 空 {len(empties)} | <50字 {len(shorts)} | "
              f"抽 200 条非子串 {not_sub}")
        if empties:
            note("✗", tier, f"{len(empties)} 条空 chunk")
        if not_sub:
            note("✗", tier, f"抽 200 条里有 {not_sub} 条不是本页语料的子串（切块改写了内容？）")

        
        rep = json.load(io.open(os.path.join(BASEINDEX, tier, "build_report.json"), encoding="utf-8"))
        has_hash = cmeta["content_hash"] in json.dumps(rep, ensure_ascii=False)
        if not has_hash:
            note("⚠", tier, "build_report.json 未内嵌语料 content_hash（只写了路径）")

    
    tot = cmeta["total_chars"]
    for tier, rows in loaded.items():
        s = sum(len(r["text"]) for r in rows)
        print(f"  {tier}: chunk 字符合计 {s:,} / 语料 {tot:,} = {s/tot:.3f}")
        if s < tot * 0.9:
            note("⚠", tier, f"chunk 字符总量仅为语料的 {s/tot:.1%} —— 可能有内容丢失")

    
    print("\n[审计] C/D. 向量与库")
    from src.embedder import DashScopeEmbedder
    from src.utils import Config
    cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
    emb = DashScopeEmbedder(model_name=cfg.embedding.model,
                            dimension=cfg.embedding.dimension,
                            cache_path=AUDIT_CACHE)   

    rng = random.Random(20260913)

    
    import subprocess
    rows = loaded["llamaindex"]
    
    sample_ids = rng.sample(sorted(corpus), 20)
    queries = [{"page_id": pid, "query": probe_line(corpus[pid]["text"])} for pid in sample_ids]
    out = subprocess.run([VENV_LLAMAINDEX_PY, os.path.abspath(__file__), "--faiss-probe",
                          json.dumps(queries, ensure_ascii=False)],
                         capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    line = next((l for l in (out.stdout or "").splitlines() if l.startswith("AUDIT_JSON:")), None)
    faiss_res = None
    if not line:
        note("✗", "llamaindex", f"FAISS 探针失败：{(out.stderr or '')[-200:]}")
    else:
        r = json.loads(line[len("AUDIT_JSON:"):])
        faiss_res = r
        print(f"  llamaindex: FAISS.ntotal={r['ntotal']} dim={r['dim']} vs chunks={r['n_rows']} "
              f"{'✅' if r['ntotal'] == r['n_rows'] else '✗ 不对齐'}")
        if r["ntotal"] != r["n_rows"]:
            note("✗", "llamaindex", "FAISS 条数与 chunks.jsonl 不一致")
        print(f"    向量范数: min={r['norm_min']:.4f} mean={r['norm_mean']:.4f} "
              f"max={r['norm_max']:.4f}（应≈1.0 → 已显式归一化）")
        if abs(r["norm_mean"] - 1.0) > 0.01:
            note("✗", "llamaindex", "向量未归一化")
        bad = [(i, c) for i, c in zip(r["probe_idx"], r["probe_cos"]) if c < 0.999]
        if bad:
            note("✗", "llamaindex", f"{len(bad)}/{len(r['probe_cos'])} 条存的向量与重新 embedding 不一致：{bad[:3]}")
        else:
            print(f"    抽查 {len(r['probe_cos'])} 条向量自洽 ✅（cos="
                  f"{[round(c,4) for c in r['probe_cos']]}）")

    # haystack / Chroma
    import chromadb
    cli = chromadb.PersistentClient(path=os.path.join(BASEINDEX, "haystack", "chroma"))
    col = cli.get_collection("haystack_corpus")
    md = col.metadata or {}
    print(f"  haystack: Chroma count={col.count()} vs chunks={len(loaded['haystack'])} "
          f"| metadata={md}")
    if col.count() != len(loaded["haystack"]):
        note("✗", "haystack", "Chroma 条数与 chunks.jsonl 不一致")
    if md.get("hnsw:space") != "cosine":
        note("✗", "haystack", f"distance 不是 cosine（实际 {md.get('hnsw:space')}）")
    got = col.get(ids=[r["node_id"] for r in loaded["haystack"][:5]],
                  include=["embeddings", "metadatas"])
    cvecs = np.array(got["embeddings"], dtype="float32")
    cn = np.linalg.norm(cvecs, axis=1)
    print(f"    Chroma 存储向量范数（前 5 条）: {np.round(cn,4).tolist()}")
    for rid, pid in zip(got["ids"], [m["page_id"] for m in got["metadatas"]]):
        row = next(r for r in loaded["haystack"] if r["node_id"] == rid)
        if row["page_id"] != pid:
            note("✗", "haystack", f"{rid} 的 metadata page_id 与 chunk 表不一致")

    # bm25
    import pickle
    with open(os.path.join(BASEINDEX, "bm25", "bm25.pkl"), "rb") as f:
        bm = pickle.load(f)
    print(f"  bm25: pickle 内 {len(bm['page_ids'])} 页 vs pages.jsonl {len(loaded['bm25'])} "
          f"{'✅' if len(bm['page_ids']) == len(loaded['bm25']) else '✗'}")
    if bm["page_ids"] != [r["page_id"] for r in loaded["bm25"]]:
        note("✗", "bm25", "pickle 的 page_ids 顺序与 pages.jsonl 不一致（检索会挂错页）")
    if bm["corpus_hash"] != cmeta["content_hash"]:
        note("✗", "bm25", "pickle 记录的语料 hash 与当前语料不符（陈旧索引）")

    
    print("\n[审计] E. 检索健康度（20 页抽样，用页面内独特片段回查 top-3）")
    from rank_bm25 import BM25Okapi
    import jieba

    bm25 = BM25Okapi(bm["tokenized"])
    hit_b = hit_h = 0
    for q in queries:
        pid = q["page_id"]
        toks = [t for t in jieba.cut(q["query"]) if t.strip()]
        top = bm25.get_top_n(toks, bm["page_ids"], n=3)
        hit_b += pid in top
        qv = emb.encode(q["query"]); qv = qv / (np.linalg.norm(qv) or 1.0)
        res = col.query(query_embeddings=[qv.tolist()], n_results=3)
        hit_h += pid in [m["page_id"] for m in res["metadatas"][0]]
    hit_l = faiss_res.get("search_hits", -1) if faiss_res else -1
    print(f"  top-3 命中本页：BM25 {hit_b}/20 · LlamaIndex {hit_l}/20 · Haystack {hit_h}/20")
    for tier, hit in (("bm25", hit_b), ("llamaindex", hit_l), ("haystack", hit_h)):
        if 0 <= hit < 16:
            note("⚠", tier, f"页内片段回查 top-3 仅命中 {hit}/20 —— 检索质量异常偏低")

    
    print("\n" + "=" * 72)
    bad = [f for f in findings if f[0] == "✗"]
    warn = [f for f in findings if f[0] == "⚠"]
    print(f"审计结论：✗ {len(bad)} 项 / ⚠ {len(warn)} 项")
    for f in findings:
        print(f"  {f[0]} [{f[1]}] {f[2]}")
    print("=" * 72)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
