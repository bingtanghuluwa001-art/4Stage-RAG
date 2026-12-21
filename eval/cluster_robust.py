# -*- coding: utf-8 -*-
"""Cluster-robust statistical checks."""
import argparse
import collections
import io
import json
import math
import os
import random
import re
import statistics
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

random.seed(20260911)
R = os.path.join(HERE, "results")

SCORE_FILES = {          
    "ours": "score_ours_v7.json",
    "naive": "score_naive_rag_v6.json",
    "text2sql": "score_text2sql_v6.json",
    "base": "score_base_llm_v6.json",
}
REL_FILES = {            
    "ours": "score_rel_ours_v7.json",
    "naive": "score_rel_naive_rag_v6.json",
}
OK_STR = {"EM", "hit", "correct", "pass", "correct_presented", "correct_refusal"}
MON = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月|\d{4}\s*年|20\d{2}[-/]\d{1,2}")


def ok_of(v):
    if isinstance(v, dict):
        return bool(v.get("hit@1"))
    v = str(v)
    return v in OK_STR


def load_bank():
    d = yaml.safe_load(io.open(os.path.join(HERE, "question_bank", "paper_eval_set.yaml"),
                               encoding="utf-8"))
    items = d if isinstance(d, list) else d["items"]
    return items, {i["id"]: i for i in items}


def load_scores():
    out = {}
    for sysname, f in SCORE_FILES.items():
        p = os.path.join(R, f)
        if not os.path.exists(p):
            print(f"  跳过 {sysname}（无 {f}）")
            continue
        out[sysname] = {x["id"]: ok_of(x["verdict"])
                        for x in json.load(io.open(p, encoding="utf-8"))["items"]}
    return out


def load_rel():
    out = {}
    for sysname, f in REL_FILES.items():
        p = os.path.join(R, f)
        if not os.path.exists(p):
            continue
        out[sysname] = {x["id"]: x.get("avg")
                        for x in json.load(io.open(p, encoding="utf-8"))["items"]}
    return out


def cluster_key(i, it):
    cid = i.split("-")[0]
    pages = tuple(sorted(it.get("gold_page_ids") or []))
    if cid in ("A", "B"):
        if cid == "B":
            return ("B", MON.sub("<M>", it["question"]))
        return ("A", pages or ("NOGOLD", i))
    if cid == "C":
        return ("C", pages or ("NOPAGE", i))
    st = it.get("subtype")
    if st == "d1":
        return ("D1", i)
    if st == "d2":
        return ("D2", pages or ("NOPAGE", i))
    return ("D3", MON.sub("<M>", it["question"]))


def clusters(ids, bank):
    g = collections.defaultdict(list)
    for i in ids:
        g[cluster_key(i, bank[i])].append(i)
    return g



def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        h *= d * c
        if abs(d * c - 1) < EPS:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x)
    return 1 - math.exp(math.log(1 - x) * b + math.log(x) * a - lbeta) / b * _betacf(b, a, 1 - x)


def t_p(t, df):
    if df <= 0:
        return float("nan")
    return _betainc(df / 2, 0.5, df / (df + t * t))



def cluster_sandwich(d, g):
    
    ids = list(d)
    N = len(ids)
    K = len(g)
    dbar = statistics.mean(d[i] for i in ids)
    nk = [len(v) for v in g.values()]
    S = [sum(d[i] for i in v) for v in g.values()]
    var = sum((s - n * dbar) ** 2 for s, n in zip(S, nk)) / (N ** 2) * (K / (K - 1))
    se = math.sqrt(var)
    t = dbar / se if se > 0 else float("inf")
    return dbar, se, t, t_p(t, K - 1), K, N


def cluster_collapsed(d, g):
    ms = [statistics.mean(d[i] for i in v) for v in g.values()]
    K = len(ms)
    if K < 2:
        return float("nan"), K
    m, s = statistics.mean(ms), statistics.stdev(ms)
    if s == 0:
        return (0.0 if m == 0 else float("nan")), K
    return t_p(m / (s / math.sqrt(K)), K - 1), K


def cluster_signflip(d, g, n_perm=200000):
    S = [sum(d[i] for i in v) for v in g.values()]
    obs, K = abs(sum(S)), len(S)
    if K > 22:
        cnt = sum(1 for _ in range(n_perm)
                  if abs(sum(x if random.getrandbits(1) else -x for x in S)) >= obs - 1e-12)
        return (cnt + 1) / (n_perm + 1), K, False
    cnt = 0
    for m in range(1 << K):
        s = sum(S[j] if (m >> j) & 1 else -S[j] for j in range(K))
        if abs(s) >= obs - 1e-12:
            cnt += 1
    return cnt / (1 << K), K, True


def naive_mcnemar(pairs):
    b = sum(1 for a, c in pairs if a and not c)
    c = sum(1 for a, c in pairs if not a and c)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2), b, c


def holm(pvals):
    
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [None] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        v = min(1.0, pvals[i] * (m - rank))
        prev = max(prev, v)
        adj[i] = prev
    return adj



SUBSETS = {
    "A EM 参数": lambda i, it: i.startswith("A-") and it.get("judge_mode") != "relevance",
    "B 数据": lambda i, it: i.startswith("B-"),
    "C 图谱": lambda i, it: i.startswith("C-") and it.get("subtype") == "graph",
    "C 日志": lambda i, it: i.startswith("C-") and it.get("subtype") == "log",
    "C 全 144": lambda i, it: i.startswith("C-"),
    "D 边界": lambda i, it: i.startswith("D-"),
    "全部": lambda i, it: True,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/results/cluster_robust.json")
    args = ap.parse_args()

    items, bank = load_bank()
    scores = load_scores()
    rel = load_rel()
    print(f"题库 {len(bank)} 题；判分系统 {list(scores)}；相关性系统 {list(rel)}\n")

    results = []
    pvals = []

    print("=" * 118)
    print("二值指标（EM/诊断/拒答）：ours vs naive —— 题目级 vs 簇稳健")
    print("=" * 118)
    hdr = (f"{'子集':14s} {'n':>4s} {'K':>4s} {'Δ':>7s} | {'题目级McNemar':>13s} | "
           f"{'簇稳健t':>8s} {'p':>10s} | {'符号翻转p':>10s} | {'簇塌缩p':>10s}")
    print(hdr); print("-" * len(hdr))
    for lab, pred in SUBSETS.items():
        ids = [i for i in sorted(bank) if pred(i, bank[i])]
        ids = [i for i in ids if i in scores.get("ours", {}) and i in scores["naive"]]
        if not ids:
            continue
        pn, b, c = naive_mcnemar([(scores["ours"][i], scores["naive"][i]) for i in ids])
        d = {i: int(scores["ours"][i]) - int(scores["naive"][i]) for i in ids}
        g = clusters(ids, bank)
        dbar, se, t, ps_w, K, N = cluster_sandwich(d, g)
        p_flip, _, exact = cluster_signflip(d, g)
        p_col, Kc = cluster_collapsed(d, g)
        pvals.append(p_flip)
        print(f"{lab:14s} {N:4d} {K:4d} {dbar:+7.3f} | {pn:13.3e} | "
              f"{t:8.2f} {ps_w:10.3e} | {p_flip:10.3e} | {p_col:10.3e}")
        results.append({"family": "binary", "subset": lab, "n": N, "K": K, "delta": dbar,
                        "b": b, "c": c, "p_naive_mcnemar": pn, "t_sandwich": t,
                        "p_sandwich": ps_w, "p_signflip": p_flip, "p_collapsed": p_col,
                        "signflip_exact": exact})

    print("\n" + "=" * 118)
    print("连续指标（相关性 1–5）：ours vs naive")
    print("=" * 118)
    hdr2 = (f"{'子集':14s} {'n':>4s} {'K':>4s} {'Δ':>7s} | {'题目级配对t':>12s} | "
            f"{'簇稳健t':>8s} {'p':>10s} | {'符号翻转p':>10s} | {'簇塌缩p':>10s}")
    print(hdr2); print("-" * len(hdr2))
    for lab, pred in SUBSETS.items():
        ids = [i for i in sorted(bank) if pred(i, bank[i])]
        ids = [i for i in ids if rel.get("ours", {}).get(i) is not None
               and rel.get("naive", {}).get(i) is not None]
        if not ids:
            continue
        d = {i: rel["ours"][i] - rel["naive"][i] for i in ids}
        vals = [d[i] for i in ids]
        tn = statistics.mean(vals) / (statistics.stdev(vals) / math.sqrt(len(vals)))
        g = clusters(ids, bank)
        dbar, se, t, ps_w, K, N = cluster_sandwich(d, g)
        p_flip, _, exact = cluster_signflip(d, g)
        p_col, _ = cluster_collapsed(d, g)
        print(f"{lab:14s} {N:4d} {K:4d} {dbar:+7.3f} | {t_p(tn, N-1):12.3e} | "
              f"{t:8.2f} {ps_w:10.3e} | {p_flip:10.3e} | {p_col:10.3e}")
        results.append({"family": "continuous", "subset": lab, "n": N, "K": K, "delta": dbar,
                        "p_naive_paired_t": t_p(tn, N - 1), "t_sandwich": t,
                        "p_sandwich": ps_w, "p_signflip": p_flip, "p_collapsed": p_col,
                        "signflip_exact": exact})

    
    bin_p = [r["p_signflip"] for r in results if r["family"] == "binary"]
    if bin_p:
        print("\n" + "=" * 118)
        print("多重比较校正（二值族，符号翻转 p）—— 预注册族越小越容易存活")
        print("=" * 118)
        adj_holm = holm(bin_p)
        hdr3 = f"{'子集':14s} {'原始p':>11s} {'Bonf/3':>9s} {'Bonf/7':>9s} {'Holm':>11s} {'BH':>11s}"
        print(hdr3); print("-" * len(hdr3))
        m = len(bin_p)
        bh_sorted = sorted(range(m), key=lambda i: bin_p[i])
        bh = [None] * m
        prev = 1.0
        for rank in range(m - 1, -1, -1):
            i = bh_sorted[rank]
            prev = min(prev, bin_p[i] * m / (rank + 1))
            bh[i] = prev
        bi = 0
        for r in results:
            if r["family"] != "binary":
                continue
            p = r["p_signflip"]
            print(f"{r['subset']:14s} {p:11.3e} "
                  f"{'✅' if p <= 0.05/3 else '❌':>9s} "
                  f"{'✅' if p <= 0.05/max(m,1) else '❌':>9s} "
                  f"{adj_holm[bi]:11.3e} {bh[bi]:11.3e}")
            bi += 1

    io.open(os.path.join(REPO, args.out), "w", encoding="utf-8").write(
        json.dumps({"meta": {"date": "2026-09-11",
                             "note": "簇稳健检验；簇=题型抽样单位；符号翻转 K≤22 精确枚举"},
                    "results": results}, ensure_ascii=False, indent=1))
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
