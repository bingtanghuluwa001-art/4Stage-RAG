# -*- coding: utf-8 -*-
"""Decompose retrieval coverage by mechanism subset."""
import io
import json
import os
import sys
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import yaml                                                     # noqa: E402

SEEDS = [0, 1, 3]
SUBSETS = ["A/param", "A/definition", "A/principle",
           "C/graph", "C/log", "D/d2"]


def mcnemar_exact(b, c):
    
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(comb(n, i) for i in range(k + 1)) / (2 ** n) * 2)


def main():
    bank = {q["id"]: q for q in yaml.safe_load(
        io.open(REPO / "eval" / "question_bank" / "paper_eval_set.yaml",
                encoding="utf-8"))["items"]}

    def subset_of(qid):
        q = bank[qid]
        return f"{q['class']}/{q['subtype']}"

    main_pq = json.load(io.open(REPO / "eval" / "results" / "ablation_coverage.json",
                                encoding="utf-8"))["per_question"]
    seeds_pq = {}
    for s in SEEDS:
        p = REPO / "eval" / "results" / f"ablation_coverage_seed{s}.json"
        if p.exists():
            seeds_pq[s] = json.load(io.open(p, encoding="utf-8"))["per_question"]

    prod = main_pq["production"]
    ids = sorted(prod.keys())
    loo = [k[5:] for k in main_pq if k.startswith("loo::")]

    
    print("=" * 74)
    print("生产配置：按机制子集的覆盖率")
    print("-" * 74)
    print(f"{'子集':16s}{'n':>5s}{'cov_any':>10s}{'cov_frac':>10s}{'hit@1':>9s}")
    for g in SUBSETS:
        sub = [i for i in ids if subset_of(i) == g]
        if not sub:
            continue
        n = len(sub)
        print(f"{g:16s}{n:>5d}"
              f"{sum(prod[i]['cov_any'] for i in sub)/n:>10.4f}"
              f"{sum(prod[i]['cov_frac'] for i in sub)/n:>10.4f}"
              f"{sum(prod[i]['hit1'] for i in sub)/n:>9.4f}")
    cg = [i for i in ids if subset_of(i) == "C/graph"]
    cl = [i for i in ids if subset_of(i) == "C/log"]
    if cg and cl:
        d = (sum(prod[i]['cov_any'] for i in cg) / len(cg)
             - sum(prod[i]['cov_any'] for i in cl) / len(cl))
        print(f"\n★ C/graph − C/log = {d*100:+.1f}pp"
              f"   （系统描述，不需显著性检验，可直接报）")

    
    print("\n" + "=" * 74)
    print("LOO 子集效应 · McNemar 精确检验（配对，覆盖率二值）")
    print("-" * 74)
    print(f"{'组件':20s}{'子集':14s}{'n':>5s}{'失/得':>8s}{'Δpp':>9s}{'p':>10s}  显著")
    tests = []
    for name in loo:
        key = f"loo::{name}"
        for g in SUBSETS:
            sub = [i for i in ids if subset_of(i) == g]
            lost = sum(1 for i in sub
                       if prod[i]["cov_any"] and not main_pq[key][i]["cov_any"])
            gained = sum(1 for i in sub
                         if main_pq[key][i]["cov_any"] and not prod[i]["cov_any"])
            if lost == 0 and gained == 0:
                continue
            p = mcnemar_exact(lost, gained)
            d = (gained - lost) / len(sub) * 100
            tests.append((name, g, lost, gained, p))
            mark = "★" if p < 0.05 else ("·" if p < 0.10 else "")
            print(f"{name:20s}{g:14s}{len(sub):>5d}{f'{lost}/{gained}':>8s}"
                  f"{d:>+9.2f}{p:>10.4f}  {mark}")

    if tests:
        m = len(tests)
        best = min(tests, key=lambda t: t[4])
        thr = 0.05 / m
        print(f"\n多重比较：共 {m} 个检验；BH-FDR 口径下最小 p 需 ≤ {thr:.4f}")
        print(f"  最小 p = {best[4]:.4f}（{best[0]} on {best[1]}）→ "
              f"{'✅ 可宣称发现' if best[4] <= thr else '❌ 无一通过校正，只能作方向性陈述'}")

    
    if len(seeds_pq) == len(SEEDS):
        print("\n" + "=" * 74)
        print("跨种子符号一致性（题数差，非 pp）—— 只排除 hash 顺序噪声，≠ 显著")
        print("-" * 74)
        print(f"{'组件':20s}{'子集':14s}" + "".join(f"{'s'+str(s):>7s}" for s in SEEDS) + "   符号")
        for name in loo:
            key = f"loo::{name}"
            for g in SUBSETS:
                sub = [i for i in ids if subset_of(i) == g]
                ds = [sum(seeds_pq[s][key][i]["cov_any"] - seeds_pq[s]["production"][i]["cov_any"]
                          for i in sub) for s in SEEDS]
                if all(d == 0 for d in ds):
                    continue
                sign = ("恒零" if all(d == 0 for d in ds)
                        else "3/3 正" if all(d > 0 for d in ds)
                        else "3/3 负" if all(d < 0 for d in ds)
                        else f"★ 不稳定 {ds}")
                print(f"{name:20s}{g:14s}"
                      + "".join(f"{d:>7d}" for d in ds) + f"   {sign}")


if __name__ == "__main__":
    main()
