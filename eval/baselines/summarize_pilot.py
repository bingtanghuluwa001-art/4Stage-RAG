"""Summarize pilot40 smoke-test results."""

import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

RESULTS = os.path.join(REPO, "eval", "results")
TIERS = [("ours（参照·冻结答案）", "ours"), ("0 BM25", "bm25"),
         ("1 LlamaIndex", "llamaindex"), ("2 Haystack", "haystack"), ("5 LightRAG", "lightrag")]


def load(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(io.open(path, encoding="utf-8"))
    except Exception:
        return None


def pct(x, n):
    return f"{x}/{n} = {x/n:.1%}" if n else "—"


def _rel_mean(rel, cls):
    
    if not rel:
        return "—"
    vals = []
    for it in rel.get("items", []):
        if it.get("class") != cls:
            continue
        js = [it.get(k) for k in ("j1_t03", "j2_t07")]
        nums = []
        for j in js:
            try:
                nums.append(float(j))
            except (TypeError, ValueError):
                pass
        if nums:
            vals.append(sum(nums) / len(nums))
    return f"{sum(vals)/len(vals):.2f}（n={len(vals)}）" if vals else "—"


def main() -> int:
    rows, anomalies = [], []
    for label, tier in TIERS:
        ans = load(os.path.join(RESULTS, f"pilot40_{tier}.json"))
        sc = load(os.path.join(RESULTS, f"pilot40_{tier}_score.json"))
        rel = load(os.path.join(RESULTS, f"pilot40_{tier}_rel.json"))
        if not ans:
            rows.append({"label": label, "note": "答案缺失"})
            continue
        items = ans.get("items") or ans.get("results") or []
        s = (sc or {}).get("summary", {})

        def rate(d, key="em_rate", nkey="n"):
            
            v = (d or {}).get(key)
            n = (d or {}).get(nkey, 0) or 0
            if v is None or not n:
                return "—"
            return f"{v:.1%}（{round(v*n)}/{n}）"

        r = {"label": label, "n": len(items), "tier": tier,
             "A-EM": rate(s.get("A")),
             "B": rate(s.get("B")),
             "C@1": rate(s.get("C"), "graph_log_hit@1", "graph_log_n"),
             "C@3": rate(s.get("C"), "graph_log_hit@3", "graph_log_n"),
             "D": rate(s.get("D"), "correct_rate"),
             "A-rel": _rel_mean(rel, "A"),
             
             
             
             "B_note": ("N/A（该档未接入实例层数据）" if tier == "lightrag" else None),
             "C_by": s.get("C", {}).get("by_subtype", {}),
             "D_by": s.get("D", {}).get("by_subtype", {}),
             "tokens": sum((i.get("tokens_used") or {}).get("prompt", 0)
                           + (i.get("tokens_used") or {}).get("completion", 0) for i in items),
             "elapsed": (ans.get("meta") or {}).get("elapsed_sec", "—"),
             }
        
        dump = None
        for cand in (f"pilot40_{tier}_dump.jsonl", f"tier_{tier}_dump.jsonl"):
            p = os.path.join(RESULTS, cand)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                dump = p
                break
        if dump:
            binds, tot = 0, 0
            for line in io.open(dump, encoding="utf-8"):
                if not line.strip():
                    continue
                d = json.loads(line)
                tot += 1
                if d.get("ctx_budget_binding"):
                    binds += 1
            r["预算约束率"] = f"{binds}/{tot} = {binds/tot:.0%}" if tot else "—"
        else:
            r["预算约束率"] = "—"
        empty = [i["id"] for i in items if not (i.get("answer") or "").strip()]
        errs = [i["id"] for i in items if i.get("error")]
        trunc = [i["id"] for i in items if i.get("gen_finish_reason") == "length"]
        if empty or errs or trunc:
            anomalies.append((label, empty, errs, trunc))
        rows.append(r)

    out = ["# 基线冒烟测试汇总（pilot40）", "",
           f"题集：`eval/question_bank/pilot40.yaml`（4 类各 10 题，子类与判分路径全覆盖）",
           f"判分器：冻结版（`内部设计文档`）", "",
           "## 一、主表（40 题）", "",
           "| 系统 | A-EM | A-rel(1-5) | B | C hit@1 | C hit@3 | D 正确率 |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("note"):
            out.append(f"| {r['label']} | — | — | — | — | — | {r['note']} |")
        else:
            b = r["B_note"] or r["B"]
            out.append(f"| {r['label']} | {r['A-EM']} | {r['A-rel']} | {b} | "
                       f"{r['C@1']} | {r['C@3']} | {r['D']} |")
    out += ["", "> **C 相关性（1–5）不在此表**：该列已于 2026-09-13 移除"
                "（判分器盲判、两次判定差 ≥2 分的题占 36%、ρ=0.326、随 max_tokens 漂移）。"
                "C 类只报 hit@1/@3 —— 见 `内部设计文档` §6。", ""]

    out += ["", "## 二、子类分解", "",
            "| 系统 | C graph | C log | D d1 | D d2 | D d3 |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("note"):
            continue
        cb, db = r["C_by"], r["D_by"]
        GOOD_D = ("correct_refusal", "correct_presented")     

        def g_c(d, k):
            v = d.get(k) or {}
            return f"{v.get('hit@1', 0)}/{v.get('n', 0)}" if v else "—"

        def g_d(d, k):
            v = d.get(k) or {}
            tot = sum(v.values())
            ok = sum(c for verdict, c in v.items() if verdict in GOOD_D)
            return f"{ok}/{tot}" if tot else "—"
        out.append(f"| {r['label']} | {g_c(cb,'graph')} | {g_c(cb,'log')} | "
                   f"{g_d(db,'d1')} | {g_d(db,'d2')} | {g_d(db,'d3')} |")

    out += ["", "## 三、成本与耗时", "",
            "| 系统 | 累计 tokens | 耗时(s) | 预算约束率 |", "|---|---:|---:|---:|"]
    for r in rows:
        if r.get("note"):
            continue
        out.append(f"| {r['label']} | {r['tokens']:,} | {r['elapsed']} | {r['预算约束率']} |")

    out += ["", "## 四、异常清单", ""]
    if not anomalies:
        out.append("无（无空答案 / 无 error / 无输出截断）")
    else:
        for label, e, er, t in anomalies:
            out.append(f"- **{label}**：空答案 {len(e)} {e[:5]}｜error {len(er)} {er[:5]}｜截断 {len(t)} {t[:5]}")

    md = "\n".join(out) + "\n"
    with io.open(os.path.join(RESULTS, "pilot40_summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)
    print(f"[summary] 已写 eval/results/pilot40_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
