"""Main-table significance tests with BH-FDR correction."""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
os.chdir(REPO)
sys.path.insert(0, REPO)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import yaml

RESULTS = os.path.join(REPO, "eval", "results")
EVAL_SET = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")


OURS_AD = "eval/results/_ours_AD_frozen.json"          # A-EM + D
OURS_B = "eval/results/paper_ours_v7.json"             # B
OURS_C = "eval/results/_clean144_score.json"           
OURS_C_PATCH = "eval/results/_clean144_miss_rejudge_20260914.json"

FROZEN_TOTALS = {"A": (179, 180), "B": (384, 389), "C": (127, 144), "D": (93, 100)}

TIERS = [("0 BM25", "bm25", True), ("1 Naive RAG", "llamaindex", True),
         ("2 Advanced RAG", "haystack", True),
         ("3 LightRAG", "lightrag", False),
         ("base_llm (非 RAG 对照)", "base_llm", False)]

D_CORRECT = ("correct_refusal", "correct_presented")
METRIC_NAME = {"A": "A 参数 EM", "B": "B 数据 EM", "C": "C 诊断 hit@1",
               "D": "D 拒答正确率"}



def exact_binom_p(k, tot):
    
    if tot == 0:
        return 1.0
    return sum(math.comb(tot, i) * 0.5 ** tot for i in range(k, tot + 1))


def mcnemar(v1, v2, ids):
    
    n01 = n10 = 0
    for i in ids:
        a, b = bool(v1.get(i)), bool(v2.get(i))
        if not a and b:
            n01 += 1
        elif a and not b:
            n10 += 1
    tot = n01 + n10
    if tot == 0:
        return n01, n10, 1.0, 1.0
    p_one = exact_binom_p(n10, tot)
    return n01, n10, p_one, min(1.0, 2 * p_one)


def bh_fdr(pvals):
    
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        q[i] = prev
    return q


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"



def _load_judge_module():
    
    path = os.path.join(REPO, "eval", "judge_answers.py")
    spec = importlib.util.spec_from_file_location("_frozen_judge", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    return hashlib.sha256(io.open(path, "rb").read()).hexdigest()[:16]


def ours_verdicts(questions, judge):
    
    q_by_id = {q["id"]: q for q in questions}
    v = {"A": {}, "B": {}, "C": {}, "D": {}}
    src = {}

    ad = json.load(io.open(OURS_AD, encoding="utf-8"))
    src["A/D"] = f"{OURS_AD} (sha256:{_sha(OURS_AD)})"
    for it in ad.get("items", []):
        q = q_by_id.get(it["id"])
        if not q:
            continue
        ans = it.get("answer", "") or ""
        if q["class"] == "A":
            if q.get("judge_mode") == "relevance":
                continue                       
            v["A"][it["id"]] = bool(judge.judge_a(q, ans))
        elif q["class"] == "D":
            v["D"][it["id"]] = judge.judge_d(q, ans) in D_CORRECT

    b = json.load(io.open(OURS_B, encoding="utf-8"))
    src["B"] = f"{OURS_B} (sha256:{_sha(OURS_B)})"
    for it in b.get("items", []):
        q = q_by_id.get(it["id"])
        if q and q["class"] == "B":
            v["B"][it["id"]] = bool(judge.judge_b(q, it.get("answer", "") or ""))

    c = json.load(io.open(OURS_C, encoding="utf-8"))
    patch = json.load(io.open(OURS_C_PATCH, encoding="utf-8"))
    src["C"] = (f"{OURS_C} (sha256:{_sha(OURS_C)}) + "
                f"{OURS_C_PATCH} (sha256:{_sha(OURS_C_PATCH)})")
    for it in c.get("items", []):
        h1 = bool((it.get("verdict") or {}).get("hit@1"))
        if it["id"] in patch:                  
            h1 = bool(patch[it["id"]]["hit@1"])
        v["C"][it["id"]] = h1
    return v, src


def tier_verdicts(path, questions):
    
    q_by_id = {q["id"]: q for q in questions}
    d = json.load(io.open(path, encoding="utf-8"))
    v = {"A": {}, "B": {}, "C": {}, "D": {}}
    for it in d.get("items", []):
        q = q_by_id.get(it["id"])
        if not q:
            continue
        cls, verdict = q["class"], it.get("verdict")
        if cls == "A":
            if q.get("judge_mode") == "relevance":
                continue
            v["A"][it["id"]] = verdict == "EM"
        elif cls == "B":
            v["B"][it["id"]] = verdict == "EM"
        elif cls == "C":
            v["C"][it["id"]] = bool((verdict or {}).get("hit@1"))
        elif cls == "D":
            v["D"][it["id"]] = verdict in D_CORRECT
    return v



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="main_")
    ap.add_argument("--out", default=os.path.join(RESULTS, "main_table_stats.md"))
    ap.add_argument("--json", default=os.path.join(RESULTS, "main_table_stats.json"))
    args = ap.parse_args()

    data = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8")) or {}
    questions = data.get("items", [])
    q_by_id = {q["id"]: q for q in questions}
    judge = _load_judge_module()

    ours, ours_src = ours_verdicts(questions, judge)

    
    print("== ours 冻结总数自检 ==")
    bad = []
    for cls, (exp_ok, exp_n) in FROZEN_TOTALS.items():
        got_n = len(ours[cls])
        got_ok = sum(1 for x in ours[cls].values() if x)
        flag = "OK " if (got_ok, got_n) == (exp_ok, exp_n) else "✗✗ 不符"
        if flag != "OK ":
            bad.append(cls)
        print(f"  {cls}: 实算 {got_ok}/{got_n} vs 冻结 {exp_ok}/{exp_n}  {flag}")
    for k, s in ours_src.items():
        print(f"  源[{k}] = {s}")

    comps = []
    for label, tier, in_b in TIERS:
        path = os.path.join(RESULTS, f"{args.prefix}{tier}_score.json")
        if not os.path.exists(path):
            print(f"  [skip] {label}：缺 {os.path.basename(path)}")
            continue
        tv = tier_verdicts(path, questions)
        metrics = ["A", "C", "D"] + (["B"] if in_b else [])
        for m in metrics:
            ids = sorted(set(ours[m]) & set(tv[m]))
            n01, n10, p1, p2 = mcnemar(ours[m], tv[m], ids)
            ok_o = sum(1 for i in ids if ours[m][i])
            ok_t = sum(1 for i in ids if tv[m][i])
            comps.append({"metric": m, "baseline": label, "tier": tier,
                          "n": len(ids), "ours_ok": ok_o, "base_ok": ok_t,
                          "n01": n01, "n10": n10, "p_one": p1, "p_two": p2})

    if comps:
        qs = bh_fdr([c["p_two"] for c in comps])
        for c, q in zip(comps, qs):
            c["q_bh"] = q

    # ---------------- markdown ----------------
    out = ["# 主表显著性检验（ours vs 四档基线）", "",
           "> 比例型指标走 **McNemar 精确检验**（同题配对）；"
           "p 为双侧，q 为 **BH-FDR** 校正后（族 = 本表实际报告的全部比较）。",
           "> `n10` = ours 对/基线败，`n01` = ours 败/基线对。", "",
           f"**校正族 m = {len(comps)}**"
           f"（5 基线 × A/C/D + 文本档 × B；`base_llm` 已加入，B 行不计分）。", ""]
    if not comps:
        out.append("_暂无 `_score.json` 产物，无法检验。_")
    else:
        out += ["| 指标 | 基线 | n | ours | 基线 | n10 | n01 | p（双侧）| q（BH-FDR）| 判定 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in sorted(comps, key=lambda x: (x["metric"], x["baseline"])):
            out.append(f"| {METRIC_NAME[c['metric']]} | {c['baseline']} | {c['n']} "
                       f"| {c['ours_ok']} | {c['base_ok']} | {c['n10']} | {c['n01']} "
                       f"| {c['p_two']:.3g} | {c['q_bh']:.3g} | {stars(c['q_bh'])} |")

    if bad:
        out += ["", f"> ⚠️ **冻结总数自检未通过：{', '.join(bad)}** —— "
                    f"上面的判定不可信，先核对 ours 的产物来源。"]

    md = "\n".join(out) + "\n"
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with io.open(args.json, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"family_m": len(comps), "ours_sources": ours_src,
                   "ours_frozen_check": {c: [sum(1 for x in ours[c].values() if x),
                                             len(ours[c])] for c in "ABCD"},
                   "frozen_mismatch": bad, "comparisons": comps},
                  f, ensure_ascii=False, indent=1)
    print(md)
    print(f"[stats] 已写 {os.path.relpath(args.out, REPO)} + {os.path.relpath(args.json, REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
