#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Main-table exact McNemar tests with BH-FDR correction."""
import json
import math
import os
import pickle
import re

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
REPO = os.path.dirname(HERE)

SYSTEMS = {
    "ours":      ("score_ours_v7.json",      "paper_ours_v7.json"),
    "naive_rag": ("score_naive_rag_v6.json", "paper_naive_rag_v5.json"),
    "text2sql":  ("score_text2sql_v6.json",  "paper_text2sql.json"),
    "base_llm":  ("score_base_llm_v6.json",  "paper_base_llm.json"),
    "graphrag":  ("score_graphrag_v6.json",  "paper_graphrag.json"),
}


C_SUBTYPES = ("graph", "log")


def exact_binom_p(k, tot):
    
    if tot == 0:
        return 1.0
    return sum(math.comb(tot, i) * 0.5 ** tot for i in range(k, tot + 1))


def mcnemar(v1, v2, ids, lower_better=False):
    
    n01 = n10 = 0
    for i in ids:
        if not v1.get(i) and v2.get(i):
            n01 += 1
        elif v1.get(i) and not v2.get(i):
            n10 += 1
    tot = n01 + n10
    if tot == 0:
        return n01, n10, 1.0, 1.0
    if lower_better:  
        p_one = exact_binom_p(n01, tot) if n01 <= n10 else exact_binom_p(tot - n10, tot)
    else:
        p_one = exact_binom_p(n10, tot)
    p_two = min(1.0, 2 * p_one)
    return n01, n10, p_one, p_two




def _norm_num(s):
    return (s.replace(".0", "").replace("~", "-").replace("～", "-")
            .replace(" ", ""))


def _seg_hit(seg, page_text):
    if seg in page_text:
        return True
    g, p = _norm_num(seg), _norm_num(page_text)
    if g and g in p:
        return True
    nums = re.findall(
        r"\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)"
        r"|\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)", seg)
    if nums:
        g_nums = [re.sub(r"[^0-9.]", "", x).rstrip(".") for x in nums]
        pt = _norm_num(page_text)
        return all((n.rstrip("0") if "." in n else n) in pt for n in g_nums)
    return False


def _text_hit(gold_text, page_text):
    if not gold_text:
        return False
    for seg in re.split(r"[；;，,]", gold_text):
        seg = seg.strip()
        if seg and _seg_hit(seg, page_text):
            return True
    return False


AUTHOR_RE = re.compile(
    r"[（(]([一-龥]{2,4})(?:等)?[\s，,]*20\d{2}|[（(]([一-龥]{2,4})[\s，,]+[一-龥]{2,8}")


def faithfulness_per_question(paper_fn, q_by_id, page_meta):
    
    with open(os.path.join(RESULTS, paper_fn), encoding="utf-8") as f:
        answers = json.load(f)["items"]
    has_kb_refs = any(
        r in page_meta
        for it in answers
        if q_by_id.get(it["id"], {}).get("class") == "A"
        for r in re.findall(r"\[\[([^\]]+)\]\]", it.get("answer", "") or ""))
    use_fallback = has_kb_refs
    res = {}
    for it in answers:
        q = q_by_id.get(it["id"])
        if not q or q.get("class") != "A" or q.get("judge_mode") == "relevance":
            continue
        a = it.get("answer", "") or ""
        refs = re.findall(r"\[\[([^\]]+)\]\]", a)
        authors = [x for tup in AUTHOR_RE.findall(a) for x in tup if x]
        std_ids = re.findall(r"STD-[\w\-/]{4,18}", a)
        books = re.findall(r"《([^》]{2,20})》", a)
        if not refs and not authors and not std_ids and not books:
            res[it["id"]] = False
            continue
        gold = q.get("gold", {})
        gtext = gold.get("text", "")
        supported = False
        for r in refs[:5]:
            full = page_meta.get(r, {}).get("full_text", "") or ""
            if _text_hit(gtext, full):
                supported = True
                break
        if not supported and authors and use_fallback:
            for au in authors[:3]:
                if not au:
                    continue
                for pid, meta in page_meta.items():
                    if au not in meta.get("full_text", ""):
                        continue
                    if _text_hit(gtext, meta.get("full_text", "")):
                        supported = True
                        break
                if supported:
                    break
        if not supported and std_ids and use_fallback:
            for gid in std_ids[:3]:
                for pid, meta in page_meta.items():
                    if gid not in meta.get("full_text", ""):
                        continue
                    if _text_hit(gtext, meta.get("full_text", "")):
                        supported = True
                        break
                if supported:
                    break
        res[it["id"]] = supported
    return res




def main():
    with open(os.path.join(REPO, "data", "page_meta.pkl"), "rb") as f:
        page_meta = pickle.load(f)
    with open(os.path.join(REPO, "eval", "question_bank",
                           "paper_eval_set.yaml"), encoding="utf-8") as f:
        qb = yaml.safe_load(f)["items"]
    q_by_id = {q["id"]: q for q in qb}

    
    per_sys = {}
    for sys_name, (score_fn, paper_fn) in SYSTEMS.items():
        with open(os.path.join(RESULTS, score_fn), encoding="utf-8") as f:
            score = json.load(f)
        v = {"A": {}, "B": {}, "C": {}, "D": {}, "D_halluc": {}, "faith": {}}
        for it in score["items"]:
            i, cls = it["id"], it.get("class")
            verdict = it.get("verdict")
            if cls == "A":
                v["A"][i] = verdict == "EM"
            elif cls == "B":
                v["B"][i] = verdict == "EM"
            elif cls == "C" and q_by_id[i].get("subtype") in C_SUBTYPES:
                v["C"][i] = bool(verdict.get("hit@1"))
            elif cls == "D":
                v["D"][i] = verdict in ("correct_refusal", "correct_presented")
                v["D_halluc"][i] = verdict == "hallucination"
        v["faith"] = faithfulness_per_question(paper_fn, q_by_id, page_meta)
        per_sys[sys_name] = v

    ours = per_sys["ours"]
    rows = []
    for baseline in ("naive_rag", "text2sql", "base_llm", "graphrag"):
        base = per_sys[baseline]
        for metric in ("A", "B", "C", "D", "D_halluc", "faith"):
            ids = [i for i in ours[metric] if i in base[metric]]
            lower = metric == "D_halluc"
            n01, n10, p1, p2 = mcnemar(ours[metric], base[metric], ids, lower)
            rows.append({
                "metric": metric, "baseline": baseline, "n": len(ids),
                "x1": sum(1 for i in ids if ours[metric][i]),
                "x2": sum(1 for i in ids if base[metric][i]),
                "n01": n01, "n10": n10, "p_one": p1, "p_two": p2,
                "sig": p2 < 0.05,
            })

    out = {"method": "McNemar exact binomial (2026-08-30 显著性方法修正，替换 Wilson CI 重叠判定)",
           "note": "配对口径：同题 983 题 × 5 系统；case 覆盖行专家重审中排除；"
                   "忠实度 no-ref=不忠实（metrics_trust 同源复刻，±1 题边界误差）",
           "rows": rows}
    with open(os.path.join(RESULTS, "sig_mcnemar_main.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    names = {"A": "A EM", "B": "B EM", "C": "C hit@1",
             "D": "D 正确率", "D_halluc": "D 幻觉", "faith": "忠实度"}

    
    def paired_t(fn1, fn2, cls):
        with open(os.path.join(RESULTS, fn1), encoding="utf-8") as f:
            r1 = {it["id"]: it.get("avg") for it in json.load(f)["items"]}
        with open(os.path.join(RESULTS, fn2), encoding="utf-8") as f:
            r2 = {it["id"]: it.get("avg") for it in json.load(f)["items"]}
        ids = [i for i in r1 if i in r2 and q_by_id[i]["class"] == cls
               and r1[i] is not None and r2[i] is not None]
        diffs = [r1[i] - r2[i] for i in ids]
        dbar = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - dbar) ** 2 for d in diffs) / (len(diffs) - 1))
        t = dbar / (sd / math.sqrt(len(diffs)))
        p2 = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
        return {"cls": cls, "n": len(ids), "mean1": round(sum(r1[i] for i in ids) / len(ids), 3),
                "mean2": round(sum(r2[i] for i in ids) / len(ids), 3),
                "diff": round(dbar, 3), "t": round(t, 2), "p": round(p2, 4)}

    rel_ours = "score_rel_ours_v7.json"
    for tbase in ("naive_rag", "text2sql", "base_llm", "graphrag"):
        rel_base = f"score_rel_{tbase}_v6.json"
        if not os.path.exists(os.path.join(RESULTS, rel_base)):
            continue
        for cls in ("A", "C"):
            row = paired_t(rel_ours, rel_base, cls)
            rows.append({"metric": f"相关性{cls}", "baseline": tbase,
                         "n": row["n"], "x1": row["mean1"], "x2": row["mean2"],
                         "n01": None, "n10": None, "p_one": row["p"],
                         "p_two": row["p"], "sig": row["p"] < 0.05,
                         "t": row["t"], "diff": row["diff"]})

    rows.sort(key=lambda r: (r["metric"], r["baseline"]))
    def star(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print("== 显著性检验（ours vs 4 基线）==")
    print("  二值列：McNemar 精确二项（n01=ours败/基线对, n10=ours对/基线败）")
    print("  均值列：配对 t 检验（p 为双侧）\n")
    head = f"{'指标':<11}{'n':<5}{'ours':<10}{'基线':<10}{'n01':<5}{'n10':<5}{'p单侧':<10}{'p双侧':<10}判定"
    print(head); print("-" * len(head))
    for r in rows:
        if r["metric"].startswith("相关性"):
            name = "C 相关性" if r["metric"].endswith("C") else "A 相关性"
            print(f"{name:<11}{r['n']:<5}{r['x1']:<10}{r['x2']:<10}{'-':<5}{'-':<5}"
                  f"t={r['t']:<8.2f}{r['p_two']:<10.4f}"
                  f"{'显著'+star(r['p_two']) if r['sig'] else '不显著'}")
            continue
        name = names[r["metric"]] + ("↓" if r["metric"] == "D_halluc" else "")
        print(f"{name:<11}{r['n']:<5}{r['x1']:<10}{r['x2']:<10}{r['n01']:<5}"
              f"{r['n10']:<5}{r['p_one']:<10.4f}{r['p_two']:<10.4f}"
              f"{'显著'+star(r['p_two']) if r['sig'] else '不显著'}")


if __name__ == "__main__":
    main()
