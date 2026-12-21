# -*- coding: utf-8 -*-
"""Retrieval-layer ablation: hit@1, hit@5, and coverage compared side by side."""
import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

env = REPO / ".env"
if env.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(env)
    except ImportError:
        pass

import yaml                                                     # noqa: E402
from src.utils import Config                                    # noqa: E402
from src.data_module import DataModule                          # noqa: E402
from eval.run_baselines import load_index                       # noqa: E402
from src.retriever import HybridRetriever                       # noqa: E402
import src.retriever as R                                       # noqa: E402


PAGE_PAT = re.compile(r"页面: \[\[(.+?)\]\]")

LOO_COMPONENTS = ["多路查询变体", "类型加权/表格加成", "症状词置顶", "拒答门",
                  "BM25/RRF 融合", "图谱扩展", "因果锚定", "启发式重排"]


def turn_off(r, idx):
    
    cfg = r.config
    if idx == 1:
        o = cfg.retrieval.multi_query_variants
        cfg.retrieval.multi_query_variants = 1
        return lambda: setattr(cfg.retrieval, "multi_query_variants", o)
    if idx == 2:
        ot, ob = cfg.retrieval.type_bias, cfg.retrieval.table_bonus
        cfg.retrieval.type_bias, cfg.retrieval.table_bonus = {}, 1.0
        return lambda: (setattr(cfg.retrieval, "type_bias", ot),
                        setattr(cfg.retrieval, "table_bonus", ob))
    if idx == 3:
        o = R.keyword_match_diagnostics
        R.keyword_match_diagnostics = lambda q, pm: []
        return lambda: setattr(R, "keyword_match_diagnostics", o)
    if idx == 4:
        ot = cfg.retrieval.reject_threshold
        od = r._distinctive_absent
        cfg.retrieval.reject_threshold = 0.0
        r._distinctive_absent = lambda q, kw, ch: False
        def undo():
            cfg.retrieval.reject_threshold = ot
            r._distinctive_absent = od
        return undo
    if idx == 5:
        o = cfg.fallback.bm25_enabled
        cfg.fallback.bm25_enabled = False
        return lambda: setattr(cfg.fallback, "bm25_enabled", o)
    if idx == 6:
        o = r._graph_expand
        r._graph_expand = lambda dh, q: []
        return lambda: setattr(r, "_graph_expand", o)
    if idx == 7:
        o = r._inject_causal_anchor
        r._inject_causal_anchor = lambda q, qt, ch: None
        return lambda: setattr(r, "_inject_causal_anchor", o)
    if idx == 8:
        o = r.reranker.rerank
        r.reranker.rerank = lambda hits, q, qtype=None, **kw: hits
        return lambda: setattr(r.reranker, "rerank", o)
    raise ValueError(idx)


def setup_rung(r, k):
    
    if k == 0:
        r.naive_mode = True
        return [lambda: setattr(r, "naive_mode", False)]
    undo = []
    r.naive_mode = False
    for i in range(1, 9):
        if k < i:
            undo.append(turn_off(r, i))
    return undo


def measure(r, bank, ids):
    
    rows = {}
    for i in ids:
        res = r.retrieve(bank[i]["question"])
        gold = set(bank[i].get("gold_page_ids") or [])
        hp = [h.page_id for h in res.hits]
        rk = next((n for n, p in enumerate(hp, 1) if p in gold), None)
        
        
        
        in_ctx = (set(PAGE_PAT.findall(res.context or ""))
                  | set(PAGE_PAT.findall(getattr(res, "fallback_context", "") or "")))
        n_cov = len(gold & in_ctx)
        rows[i] = {
            "rank": rk,
            "hit1": rk == 1,
            "hit5": bool(rk and rk <= 5),
            "cov_any": n_cov > 0,
            "cov_frac": (n_cov / len(gold)) if gold else 0.0,
            "n_gold": len(gold),
            "n_ctx_pages": len(in_ctx),
        }
    return rows


def agg(rows, ids, cls_of):
    out = {}
    for cl in ("ALL", "A", "C", "D"):
        sub = [i for i in ids if cl == "ALL" or cls_of[i] == cl]
        if not sub:
            continue
        n = len(sub)
        out[cl] = {
            "n": n,
            "hit1": round(sum(rows[i]["hit1"] for i in sub) / n, 4),
            "hit5": round(sum(rows[i]["hit5"] for i in sub) / n, 4),
            "cov_any": round(sum(rows[i]["cov_any"] for i in sub) / n, 4),
            "cov_frac": round(sum(rows[i]["cov_frac"] for i in sub) / n, 4),
            "avg_ctx_pages": round(sum(rows[i]["n_ctx_pages"] for i in sub) / n, 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/results/ablation_coverage.json")
    args = ap.parse_args()

    bank = {q["id"]: q for q in yaml.safe_load(
        io.open(REPO / "eval" / "question_bank" / "paper_eval_set.yaml",
                encoding="utf-8"))["items"]}
    ids = sorted(i for i, q in bank.items() if q.get("gold_page_ids"))
    cls_of = {i: bank[i]["class"] for i in ids}
    print(f"题集 {len(ids)} 题（gold_page_ids 非空）"
          f" · A {sum(1 for i in ids if cls_of[i]=='A')}"
          f" · C {sum(1 for i in ids if cls_of[i]=='C')}"
          f" · D {sum(1 for i in ids if cls_of[i]=='D')}\n")

    config = Config.from_yaml("config.yaml")
    DataModule(config.data_module, config.vault.path).ensure_ready()
    c, g, pm, em = load_index(config)
    r = HybridRetriever(config, c, g, pm, em)
    r.build_bm25_index()
    r.reranker.warmup()

    results = {"meta": {"date": "2026-09-13", "n": len(ids), "denominator": 474,
                        "note": "覆盖率 = gold 页出现在最终上下文（页面: [[id]]）中的比例"}}
    per_q = {}          

    t0 = time.time()
    base = measure(r, bank, ids)
    results["production"] = agg(base, ids, cls_of)
    per_q["production"] = base
    print(f"完整系统（生产配置）   {time.time()-t0:.1f}s")

    print("\n=== LOO（主形态：完整系统减一个组件）===")
    loo = {}
    for i, name in enumerate(LOO_COMPONENTS, 1):
        undo = turn_off(r, i)
        try:
            m = measure(r, bank, ids)
        finally:
            undo()
        a = agg(m, ids, cls_of)
        loo[name] = a
        per_q[f"loo::{name}"] = m
        print(f"  − {name:16s} hit@1 {a['ALL']['hit1']:.4f}  hit@5 {a['ALL']['hit5']:.4f}  "
              f"覆盖 {a['ALL']['cov_any']:.4f}   Δ覆盖 {a['ALL']['cov_any']-results['production']['ALL']['cov_any']:+.4f}")
    results["loo"] = loo

    print("\n=== 阶梯（辅形态：R0–R9）===")
    ladder = {}
    for k in range(10):
        undo = setup_rung(r, k)
        try:
            m = measure(r, bank, ids)
        finally:
            for u in reversed(undo):
                u()
            r.naive_mode = False
        ladder[f"R{k}"] = agg(m, ids, cls_of)
        per_q[f"ladder::R{k}"] = m
        a = ladder[f"R{k}"]
        print(f"  R{k:<2d} hit@1 {a['ALL']['hit1']:.4f}  hit@5 {a['ALL']['hit5']:.4f}  "
              f"覆盖 {a['ALL']['cov_any']:.4f}")
    results["ladder"] = ladder
    results["per_question"] = per_q

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\n→ {args.out}")

    
    print("\n" + "=" * 88)
    print(f"{'配置':24s} {'hit@1':>8s} {'hit@5':>8s} {'覆盖率':>8s} {'A覆盖':>8s} {'C覆盖':>8s} {'D覆盖':>8s}")
    print("-" * 88)
    p = results["production"]["ALL"]
    print(f"{'完整系统（生产）':24s} {p['hit1']:8.4f} {p['hit5']:8.4f} {p['cov_any']:8.4f} "
          f"{results['production']['A']['cov_any']:8.4f} "
          f"{results['production']['C']['cov_any']:8.4f} "
          f"{results['production']['D']['cov_any']:8.4f}")
    for name in LOO_COMPONENTS:
        a = loo[name]
        print(f"{'− ' + name:24s} {a['ALL']['hit1']:8.4f} {a['ALL']['hit5']:8.4f} {a['ALL']['cov_any']:8.4f} "
              f"{a['A']['cov_any']:8.4f} {a['C']['cov_any']:8.4f} {a['D']['cov_any']:8.4f}")
    print("=" * 88)


if __name__ == "__main__":
    main()
