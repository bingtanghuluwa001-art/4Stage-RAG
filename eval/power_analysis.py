# -*- coding: utf-8 -*-
"""Statistical power analysis."""
import argparse
import collections
import io
import json
import math
import os
import statistics
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)




from cluster_robust import cluster_key, t_p                    # noqa: E402

R = os.path.join(HERE, "results")
ALPHA = 0.05
POWER = 0.80
RHO_GRID = (0.0, 0.3, 0.5, 0.7, 0.9)       
DELTA_TARGETS = (0.03, 0.05, 0.10, 0.15)   
OK_STR = {"EM", "hit", "correct", "pass", "correct_presented", "correct_refusal"}
RETR_PASS = "pass_noanchor"                




CLASSES = [
    ("A 参数", "e2e", lambda i, it: i.startswith("A-") and it.get("judge_mode") != "relevance"),
    ("B 数据", "e2e", lambda i, it: i.startswith("B-")),
    ("C 图谱", "retr", lambda i, it: i.startswith("C-") and it.get("subtype") == "graph"),
    ("C 日志", "retr", lambda i, it: i.startswith("C-") and it.get("subtype") == "log"),
    ("D 边界", "e2e", lambda i, it: i.startswith("D-")),
]
CAL = {                                    
    "e2e": "score_naive_rag_v6.json",
    "retr": "c_recall_naive_log.json",     
}








_QTAB = {}


def t_two(p, df, lo=0.0, hi=100.0):
    
    key = (round(p, 8), df)
    if key in _QTAB:
        return _QTAB[key]
    for _ in range(50):                      
        mid = (lo + hi) / 2
        if t_p(mid, df) > p:                 
            lo = mid
        else:
            hi = mid
    _QTAB[key] = (lo + hi) / 2
    return _QTAB[key]


def t_upper(q, df):
    
    return t_two(2 * q, df)


def mde(K, sigma_d, alpha=ALPHA, power=POWER):
    
    if K < 2 or not sigma_d or sigma_d <= 0:
        return None
    df = K - 1
    return (t_upper(alpha / 2, df) + t_upper(1 - power, df)) * sigma_d / math.sqrt(K)


def k_required(delta, sigma_d, alpha=ALPHA, power=POWER, kmax=200000):
    
    if delta <= 0 or not sigma_d or sigma_d <= 0:
        return None
    if mde(kmax, sigma_d, alpha, power) > delta:
        return None
    hi = 4
    while mde(hi, sigma_d, alpha, power) > delta:
        hi *= 2
    lo = max(2, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if mde(mid, sigma_d, alpha, power) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def k_required_at_least(delta, sigma_d, k_obs, alpha=ALPHA, power=POWER):
    
    kr = k_required(delta, sigma_d, alpha, power)
    if kr is None:
        return None
    return max(kr, k_obs)


def sandwich_se(d, g):
    
    ids = list(d)
    N, K = len(ids), len(g)
    if K < 2 or N == 0:
        return None, K, N
    dbar = statistics.mean(d[i] for i in ids)
    nk = [len(v) for v in g.values()]
    S = [sum(d[i] for i in v) for v in g.values()]
    var = sum((s - n * dbar) ** 2 for s, n in zip(S, nk)) / (N ** 2) * (K / (K - 1))
    return math.sqrt(var), K, N


def mde_sandwich(K, se, alpha=ALPHA, power=POWER):
    
    if K < 2 or not se or se <= 0:
        return None
    df = K - 1
    return (t_upper(alpha / 2, df) + t_upper(1 - power, df)) * se


def k_required_sandwich(delta, se_obs, K_obs, alpha=ALPHA, power=POWER, kmax=200000):
    
    if delta <= 0 or not se_obs or se_obs <= 0:
        return None

    def m(k):
        return (t_upper(alpha / 2, k - 1) + t_upper(1 - power, k - 1)) * se_obs * math.sqrt(K_obs / k)

    if m(kmax) > delta:
        return None
    hi = max(4, K_obs)
    while m(hi) > delta:
        hi *= 2
    lo = K_obs                                
    while lo < hi:
        mid = (lo + hi) // 2
        if m(mid) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def icc_deff(cluster_vals):
    
    groups = [g for g in cluster_vals if g]
    K, N = len(groups), sum(len(g) for g in groups)
    if K < 2 or N <= K:
        return None, None, None, K, N
    sizes = [len(g) for g in groups]
    grand = sum(sum(g) for g in groups) / N
    ssb = sum(len(g) * (statistics.mean(g) - grand) ** 2 for g in groups)
    ssw = sum(sum((x - statistics.mean(g)) ** 2 for x in g) for g in groups)
    msb, msw = ssb / (K - 1), ssw / (N - K)
    n0 = (N - sum(s * s for s in sizes) / N) / (K - 1)   
    denom = msb + (n0 - 1) * msw
    icc = max(0.0, min(1.0, (msb - msw) / denom)) if denom > 0 else 0.0
    deff = 1 + (N / K - 1) * icc
    return icc, deff, N / deff, K, N


def verdict_ok(v):
    return bool(v.get("hit@1")) if isinstance(v, dict) else str(v) in OK_STR


def load_scores(fname):
    p = os.path.join(R, fname)
    if not os.path.exists(p):
        return None
    return {x["id"]: verdict_ok(x["verdict"])
            for x in json.load(io.open(p, encoding="utf-8"))["items"]}


def load_naive_retr(bank):
    
    p = os.path.join(R, CAL["retr"])
    if not os.path.exists(p):
        return None
    rows = json.load(io.open(p, encoding="utf-8"))["rows"]
    out = {}
    for r in rows:
        gold = set(r.get("gold_pages") or bank.get(r["id"], {}).get("gold_page_ids") or [])
        top = r.get("top10") or []
        out[r["id"]] = 1.0 if (gold and top and top[0] in gold) else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/results/power_analysis.json")
    args = ap.parse_args()

    bank = {q["id"]: q for q in yaml.safe_load(
        io.open(os.path.join(HERE, "question_bank", "paper_eval_set.yaml"),
                encoding="utf-8"))["items"]}
    att = json.load(io.open(os.path.join(R, "recall_attr_all.json"), encoding="utf-8"))
    ours_ok = load_scores("score_ours_v7.json")
    naive_e2e = load_scores(CAL["e2e"])
    naive_retr = load_naive_retr(bank)
    if ours_ok is None:
        sys.exit("缺 score_ours_v7.json")

    
    for q, df, exp in ((0.025, 31, 2.0395), (0.20, 31, 0.853), (0.025, 10, 2.2281)):
        got = t_upper(q, df)
        assert abs(got - exp) < 5e-3, f"t 分位数自检失败 t_upper({q},{df})={got}≠{exp}"

    print("=" * 112)
    print("功效分析（阶段 B1 / P2-1）—— 簇级塌缩配对 t，α=0.05 双侧，功效 0.80")
    print("t 分位数自检通过（对齐标准 t 表）；零生成成本（确定性检索/规则判分）")
    print("=" * 112)

    
    data = {}
    for lab, kind, pred in CLASSES:
        ids = [i for i in sorted(bank) if pred(i, bank[i])]
        hit = {}
        for i in ids:
            if kind == "retr":
                r = (att.get(RETR_PASS) or {}).get(i)
                if not r:
                    continue
                gold = set(bank[i].get("gold_page_ids") or [])
                if not gold:
                    continue
                top = r.get("ctx_pages") or r["top_pages"]
                hit[i] = 1.0 if any(p in gold for p in top[:1]) else 0.0
            elif i in ours_ok:
                hit[i] = 1.0 if ours_ok[i] else 0.0
        g = collections.defaultdict(list)
        for i in hit:
            g[cluster_key(i, bank[i])].append(hit[i])
        data[lab] = {"kind": kind, "ids": sorted(hit), "hit": hit, "g": g}

    src_tag = {"e2e": "端到端判分", "retr": "检索 hit@1"}

    
    print("\n【1】簇结构与设计效应  ⚠️ 天花板列 = 簇级准确率恰为 1.0 的簇数 / 总簇数")
    print("-" * 112)
    hdr = (f"{'类':9s} {'来源':10s} {'n':>5s} {'K':>4s} {'n_eff':>7s} {'ICC':>6s} {'DEFF':>6s} "
           f"{'σ':>6s} {'天花板':>9s}")
    print(hdr); print("-" * len(hdr))
    struct = {}
    for lab, d in data.items():
        g = d["g"]
        icc, deff, neff, K, N = icc_deff(list(g.values()))
        cm = [statistics.mean(v) for v in g.values() if v]
        sig = statistics.stdev(cm) if len(cm) > 1 else 0.0
        ceil = f"{sum(1 for x in cm if x >= 1.0)}/{len(cm)}"
        struct[lab] = {"n": N, "K": K, "icc": icc, "deff": deff, "n_eff": neff,
                       "sigma": sig, "ceil": sum(1 for x in cm if x >= 1.0)}
        f = lambda x, p=2: f"{x:.{p}f}" if x is not None else "—"
        print(f"{lab:9s} {src_tag[d['kind']]:10s} {N:5d} {K:4d} {f(neff,1):>7s} {f(icc,3):>6s} "
              f"{f(deff):>6s} {f(sig,3):>6s} {ceil:>9s}")

    
    print("\n【2】ours 视角 MDE（pp）—— ⚠️ σ=0 说明已到天花板，此表退化，看【3】")
    print("    σ_d = σ·√(2(1−ρ))，假设两系统簇级 SD 相等")
    print("-" * 112)
    hdr2 = (f"{'类':9s} {'K':>4s} {'σ':>6s} | " +
            " ".join(f"{'ρ=%.1f' % r:>7s}" for r in RHO_GRID))
    print(hdr2); print("-" * len(hdr2))
    mde_ours = {}
    for lab, d in data.items():
        cm = [statistics.mean(v) for v in d["g"].values() if v]
        K = len(cm)
        sig = statistics.stdev(cm) if K > 1 else 0.0
        cells = []
        mde_ours[lab] = {}
        for rho in RHO_GRID:
            m = mde(K, sig * math.sqrt(2 * (1 - rho))) if sig > 0 else None
            mde_ours[lab][rho] = m
            cells.append(f"{m * 100:7.1f}" if m else f"{'—':>7s}")
        print(f"{lab:9s} {K:4d} {sig:6.3f} | " + " ".join(cells))

    
    print("\n【3】配对实测 MDE（pp）—— 这才是主表比较的功效量")
    print("    配对基线：端到端类用 naive 端到端判分；C 日志用 naive 检索 hit@1（同口径）")
    print("-" * 112)
    hdr3 = (f"{'类':9s} {'K':>4s} {'Δ观测':>7s} {'σ_o':>6s} {'σ_b':>6s} {'ρ̂':>7s} {'σ_d':>6s} "
            f"{'SE塌缩':>7s} {'SE三明治':>8s} {'MDE塌缩':>8s} {'MDE三明治':>9s}  备注")
    print(hdr3); print("-" * len(hdr3))
    emp, sand = {}, {}
    for lab, d in data.items():
        base = naive_e2e if d["kind"] == "e2e" else naive_retr
        if base is None:
            continue
        gg = collections.defaultdict(lambda: [[], []])
        for i in d["ids"]:
            if i not in base:
                continue
            a, b = gg[cluster_key(i, bank[i])]
            a.append(d["hit"][i]); b.append(float(base[i]))
        pairs = [(statistics.mean(a), statistics.mean(b)) for a, b in gg.values() if a and b]
        if len(pairs) < 3:
            emp[lab] = sand[lab] = None
            print(f"{lab:9s} {'—':>4s} {'—':>7s} {'—':>6s} {'—':>6s} {'—':>7s} {'—':>6s} "
                  f"{'—':>7s} {'—':>8s} {'—':>8s} {'—':>9s}  同口径配对数据不足")
            continue
        xo, xb = [p[0] for p in pairs], [p[1] for p in pairs]
        so, sb = statistics.stdev(xo), statistics.stdev(xb)
        K = len(pairs)
        note = ""
        if so == 0 or sb == 0:
            rho = None
            sig_d = max(so, sb)
            note = "σ_o=0（天花板）→ σ_d≈σ_b" if so == 0 else "σ_b=0"
        else:
            rho = statistics.correlation(xo, xb)
            sig_d = math.sqrt(so ** 2 + sb ** 2 - 2 * rho * so * sb)
        
        dd, gq = {}, collections.defaultdict(list)
        for i in d["ids"]:
            if i in base:
                dd[i] = d["hit"][i] - float(base[i])
                gq[cluster_key(i, bank[i])].append(i)
        se_s, _, _ = sandwich_se(dd, gq)
        m_c, m_s = mde(K, sig_d), (mde_sandwich(K, se_s) if se_s else None)
        dbar = statistics.mean(dd.values())
        emp[lab] = {"K": K, "sigma_o": so, "sigma_b": sb, "rho": rho,
                    "sigma_d": sig_d, "mde_collapsed": m_c, "delta": dbar}
        sand[lab] = {"se_sandwich": se_s, "mde_sandwich": m_s}
        rs = f"{rho:+.3f}" if rho is not None else "  n/a"
        print(f"{lab:9s} {K:4d} {dbar:+7.3f} {so:6.3f} {sb:6.3f} {rs:>7s} {sig_d:6.3f} "
              f"{sig_d / math.sqrt(K):7.3f} {(se_s if se_s else float('nan')):8.3f} "
              f"{(m_c * 100 if m_c else float('nan')):8.1f} "
              f"{(m_s * 100 if m_s else float('nan')):9.1f}  {note}")

    
    print("\n【4】配额表：检出目标 Δ 所需簇数 K  —— 单元格 = 塌缩·保守 / sandwich·敏感性")
    print("    「已够」= 当前 K 下 MDE 已 ≤ Δ；**不向下外推**（配额只回答要增加多少）")
    print("-" * 112)
    hdr4 = (f"{'类':9s} {'K现':>4s} | " +
            " ".join(f"{'Δ=%.0fpp' % (t * 100):>11s}" for t in DELTA_TARGETS))
    print(hdr4); print("-" * len(hdr4))
    quota = {}
    for lab, d in data.items():
        e = emp.get(lab)
        if not e:
            continue
        cells, quota[lab] = [], {}
        for delta in DELTA_TARGETS:
            kc = k_required_at_least(delta, e["sigma_d"], e["K"])
            ks = k_required_sandwich(delta, sand[lab]["se_sandwich"], e["K"]) \
                if sand.get(lab) and sand[lab]["se_sandwich"] else None
            quota[lab][delta] = {"collapsed": kc, "sandwich": ks}
            c1 = "已够" if kc == e["K"] else (str(kc) if kc else "—")
            c2 = "已够" if ks == e["K"] else (str(ks) if ks else "—")
            cells.append(f"{c1:>5s}/{c2:<5s}")
        print(f"{lab:9s} {e['K']:4d} | " + " ".join(cells))

    
    TARGET = 0.10
    print(f"\n【5】推荐题集分布（主口径 = 簇塌缩；目标 Δ={TARGET * 100:.0f}pp，功效 0.80）")
    print("-" * 112)
    print(f"{'类':9s} {'现题':>5s} {'现簇':>5s} {'簇均':>5s} {'观测Δ':>7s} "
          f"{'MDE现':>7s} {'需簇':>5s} {'建议题数':>8s}  行动")
    print("-" * 112)
    rec = []
    for lab, d in data.items():
        e = emp.get(lab)
        n_now = len(d["ids"])
        if not e:
            rec.append({"cls": lab, "n_now": n_now, "K": None, "action": "待基线"})
            print(f"{lab:9s} {n_now:5d} {'—':>5s} {'—':>5s} {'—':>7s} {'—':>7s} {'—':>5s} "
                  f"{'—':>8s}  同口径配对不可得 → 等新基线")
            continue
        K, avg = e["K"], n_now / e["K"]
        mc = e["mde_collapsed"]
        kr = k_required_at_least(TARGET, e["sigma_d"], K)
        n_rec = math.ceil(kr * avg) if kr else None
        
        if mc is not None and mc <= abs(e["delta"]):
            action = ("已足够（观测Δ显著为正）" if e["delta"] > 0
                      else "⚠️ 观测Δ显著为**负**，先查原因")
        elif kr == K:
            action = "已足够"
        else:
            action = f"扩至 {kr} 簇 / {n_rec} 题"
        rec.append({"cls": lab, "n_now": n_now, "K": K, "avg": avg,
                    "delta": e["delta"], "mde": mc, "k_req": kr, "n_rec": n_rec,
                    "action": action})
        print(f"{lab:9s} {n_now:5d} {K:5d} {avg:5.1f} {e['delta']:+7.3f} "
              f"{(mc * 100 if mc else float('nan')):7.1f} {kr:5d} "
              f"{(n_rec if n_rec else 0):8d}  {action}")

    tot_n, tot_k = sum(r["n_now"] for r in rec), sum(r["K"] or 0 for r in rec)
    print("-" * 112)
    print(f"{'合计':9s} {tot_n:5d} {tot_k:5d}")
    print("\n    读法：Δ 是**观测**差（旧基线），仅用于判断「是否已经有差异可检」；")
    print("          换新基线后 σ_d 变 → 需簇列必须重算。")

    
    print("\n" + "=" * 112)
    print("读数警示")
    print("=" * 112)
    for r in rec:
        if not r.get("K"):
            continue
        if r["delta"] < 0 and r["mde"] is not None and r["mde"] <= abs(r["delta"]):
            print(f"  ⚠️ {r['cls']}：观测差为**负**（{r['delta']:+.3f}），且已超 MDE —— "
                  f"当前配置下 ours **显著差于**该口径基线，不是「没差异」。")
        elif r["mde"] is not None and abs(r["delta"]) < r["mde"]:
            print(f"  ○ {r['cls']}：观测差 {r['delta']:+.3f} < MDE {r['mde'] * 100:.1f}pp —— "
                  f"**功效不足以宣称优越**；要么扩簇，要么改声明为「无显著差异」而非「更优」。")

    io.open(args.out, "w", encoding="utf-8").write(json.dumps(
        {"meta": {"date": "2026-09-12", "alpha": ALPHA, "power": POWER, "target_delta": TARGET,
                  "test": "簇级塌缩配对 t (df=K−1) + 簇稳健 sandwich t 敏感性",
                  "source": "recall_attr_all.json(" + RETR_PASS + " ctx_pages hit@1) "
                            "+ score_ours_v7.json + score_naive_rag_v6.json + c_recall_naive_log.json",
                  "caveat": "σ_d 由旧基线 naive 实测；基线更换后须重算。"
                            "C 图谱同口径配对数据不可得 → 配额未定。"
                            "配额不向下外推（σ_d 由天花板分布撑起，不可外推至更少簇）。"},
         "structure": struct,
         "mde_ours": {k: {str(r): v for r, v in dd.items()} for k, dd in mde_ours.items()},
         "empirical": emp, "sandwich": sand,
         "quota": {k: {str(d): v for d, v in q.items()} for k, q in quota.items()},
         "recommend": rec},
        ensure_ascii=False, indent=1))
    print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()
