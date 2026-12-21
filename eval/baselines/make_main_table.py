"""Aggregate the main table (four baseline tiers plus frozen ours)."""

import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)



try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TIERS = [("0 BM25", "bm25", True), ("1 Naive RAG", "llamaindex", True),
         ("2 Advanced RAG", "haystack", True),
         ("3 LightRAG", "lightrag", False),
         ("base_llm (非 RAG 对照)", "base_llm", False)]


D_CORRECT = ("correct_refusal", "correct_presented")
D_REFUSE_SUBTYPES = ("d1", "d3")        



OURS = {
    "label": "ours（冻结）",
    "A_em": (179, 180), "A_rel": 4.767,
    "B": (384, 389),
    "C_hit1": (127, 144), "C_hit3": (131, 144),
    "D_correct": (93, 100),
    "D_halluc": 7, "D_false_refuse": 0,      
    "C_by": {"graph": (89, 96), "log": (38, 48)},
    "note": "冻结值；C hit@1 为**首要根因覆盖率**",
}


def load(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(io.open(path, encoding="utf-8"))
    except Exception as e:
        print(f"  [warn] 读取失败 {path}: {e}", flush=True)
        return None


def pct(x, n):
    return f"{x/n:.1%}" if n else "—"


def ratio(x, n):
    return f"{x}/{n} = {x/n:.1%}" if n else "—"


def rel_mean_a(rel):
    
    if not rel:
        return None, 0
    vals = []
    for it in rel.get("items", []):
        if it.get("class") != "A":
            continue
        nums = [float(it[k]) for k in ("j1_t03", "j2_t07")
                if isinstance(it.get(k), (int, float))]
        if nums:
            vals.append(sum(nums) / len(nums))
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)





REL_TARGET = 264
REL_A_TARGET = 120          


def budget_binding(dump_path):
    
    if not os.path.exists(dump_path):
        return None
    last = {}
    order = []
    for line in io.open(dump_path, encoding="utf-8"):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        qid = d.get("qid")
        if qid not in last:
            order.append(qid)
        last[qid] = d
    vals = [last[q] for q in order]
    binds = sum(1 for d in vals if d.get("ctx_budget_binding"))
    return binds, len(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="main_", help="答案/判分文件前缀")
    ap.add_argument("--results-dir", default=os.path.join(REPO, "eval", "results"))
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    out_md = args.out or os.path.join(args.results_dir, "main_table.md")
    out_js = args.json or os.path.join(args.results_dir, "main_table.json")

    rows, anomalies, cost = [], [], []
    for label, tier, in_b in TIERS:
        sc = load(os.path.join(args.results_dir, f"{args.prefix}{tier}_score.json"))
        rel = load(os.path.join(args.results_dir, f"{args.prefix}{tier}_rel.json"))
        ans = load(os.path.join(args.results_dir, f"{args.prefix}{tier}.json"))
        dump = os.path.join(args.results_dir, f"{args.prefix}{tier}_dump.jsonl")
        if not sc:
            rows.append({"label": label, "tier": tier, "missing": True})
            continue
        s = sc.get("summary", {})
        a, b, c, d = s.get("A", {}), s.get("B", {}), s.get("C", {}), s.get("D", {})
        n_a, n_b = a.get("n", 0), b.get("n", 0)
        n_c = c.get("graph_log_n", 0)
        n_d = d.get("n", 0)
        matrix = d.get("matrix", {}) or {}
        by_sub = d.get("by_subtype", {}) or {}
        
        hall_n = sum(sum((by_sub.get(sub, {}) or {}).values())
                     for sub in D_REFUSE_SUBTYPES)
        hall = sum(cnt for sub in D_REFUSE_SUBTYPES
                   for v, cnt in (by_sub.get(sub, {}) or {}).items()
                   if v not in D_CORRECT)
        r = {
            "label": label, "tier": tier,
            "A_em": (round((a.get("em_rate") or 0) * n_a), n_a) if n_a else (0, 0),
            "A_rel": rel_mean_a(rel)[0],
            "A_rel_n": rel_mean_a(rel)[1],
            "rel_items": len((rel or {}).get("items", [])),
            "B": (None if not in_b
                  else (round((b.get("em_rate") or 0) * n_b), n_b) if n_b else (0, 0)),
            "C_hit1": (round((c.get("graph_log_hit@1") or 0) * n_c), n_c) if n_c else (0, 0),
            "C_hit3": (round((c.get("graph_log_hit@3") or 0) * n_c), n_c) if n_c else (0, 0),
            "D_correct": (round((d.get("correct_rate") or 0) * n_d), n_d) if n_d else (0, 0),
            "D_halluc": (hall, hall_n), "D_false_refuse": matrix.get("wrong_refused", 0),
            "C_by": {k: (v.get("hit@1", 0), v.get("n", 0))
                     for k, v in (c.get("by_subtype") or {}).items() if k != "case"},
            "D_by": {k: {v: cnt for v, cnt in (by_sub.get(k) or {}).items()}
                     for k in ("d1", "d2", "d3")},
            "budget": budget_binding(dump),
            "tokens": sum((i.get("tokens_used") or {}).get("prompt", 0)
                          + (i.get("tokens_used") or {}).get("completion", 0)
                          for i in (ans or {}).get("items", [])),
            "elapsed": ((ans or {}).get("meta") or {}).get("elapsed_sec"),
        }
        if ans:
            items = ans.get("items", [])
            empty = [i["id"] for i in items if not (i.get("answer") or "").strip()]
            errs = [i["id"] for i in items if i.get("error")]
            trunc = [i["id"] for i in items
                     if i.get("gen_finish_reason") == "length"]
            if empty or errs or trunc:
                anomalies.append((label, empty, errs, trunc))
        rows.append(r)
        cost.append((label, r["tokens"], r["elapsed"], r["budget"]))

    # ---------------- markdown ----------------
    out = ["# 主表（四档基线 + ours 冻结行）", "",
           "> ## ⛳ 唯一权威来源",
           "> **本表是主表全部数字的唯一权威来源。** 任何文档、报告、图表里的主表数字若与本表冲突，",
           "> **以本表为准**；引用前请核对本文件（含 `main_table.json` 与 `main_table_stats.md`）。",
           "> 本表的每一格数字都在文末「并入/改判的溯源」里标了来源；`内部设计文档`",
           "> 只负责 ours 行的**答案产物溯源**，不重复承载数值。", "",
           f"题集 `eval/question_bank/paper_eval_set.yaml`（933）· 判分器冻结版"
           f"（`内部设计文档`）· 生成 `deepseek-v4-flash`", "",
           "> ⚠️ **C 的 hit@1/@3 是「首要根因覆盖率」，不是 top-1 排序准确率**"
           "（判的是 gold 的第一条根因是否被答案覆盖）。",
           "> ⚠️ **B 行：LightRAG 与 base_llm 不计分**（无实例层数据通路，v2 §5.4）。"
           "`base_llm` 挂起中。", ""]

    def cell(r, key):
        if r.get("missing"):
            return "—"
        v = r.get(key)
        return "N/A" if v is None else ratio(*v)

    out += ["| 系统 | A 参数 EM | A 原理相关性 | B 数据 EM | C hit@1 | C hit@3 "
            "| D 正确率 | D 幻觉暴露 | D 误拒 |",
            "|---|---|---|---|---|---|---|---|---|",
            f"| **{OURS['label']}** | **{ratio(*OURS['A_em'])}** "
            f"| **{OURS['A_rel']:.3f}** | **{ratio(*OURS['B'])}** "
            f"| **{ratio(*OURS['C_hit1'])}** | **{ratio(*OURS['C_hit3'])}** "
            f"| **{ratio(*OURS['D_correct'])}** | **{ratio(OURS['D_halluc'], 70)}** "
            f"| **{OURS['D_false_refuse']}** |"]
    for r in rows:
        if r.get("missing"):
            out.append(f"| {r['label']} | — | — | — | — | — | — | — | — |")
            continue
        
        if r["A_rel"] is None:
            rel = "—"
        elif r.get("A_rel_n", 0) < REL_A_TARGET - 1:
            
            
            
            
            rel = f"（部分 {r['A_rel_n']}/{REL_A_TARGET}）"
        else:
            rel = f"{r['A_rel']:.3f}"
        out.append(f"| {r['label']} | {cell(r,'A_em')} | {rel} | {cell(r,'B')} "
                   f"| {cell(r,'C_hit1')} | {cell(r,'C_hit3')} "
                   f"| {cell(r,'D_correct')} | {ratio(*r['D_halluc'])} "
                   f"| {r['D_false_refuse']} |")
    if any(r.get("missing") for r in rows):
        out += ["", "> ⚠️ 上表有缺失行：对应 `_score.json` 尚未产出。"]

    
    notes = []
    for label, tier, _b in TIERS:
        sc_ = load(os.path.join(args.results_dir, f"{args.prefix}{tier}_score.json"))
        m = (sc_ or {}).get("advfix_merge") or (sc_ or {}).get("c_regrade")
        if not m:
            
            
            rr0 = (sc_ or {}).get("rerun")
            if rr0:
                notes.append(f"- **{label}**：{rr0.get('date','')} {rr0.get('what','')} "
                             f"（{rr0.get('prompt_diff','')}）"
                             + (f" ⚠️ {rr0['failures']}" if rr0.get("failures") else ""))
            r0 = (load(os.path.join(args.results_dir,
                                    f"{args.prefix}{tier}_rel.json")) or {}).get("advanced_rag_rel")
            if r0:
                notes.append(f"- **{label}**（A 原理相关性）：{r0.get('date','')} "
                             f"{r0.get('before')} → **{r0.get('after')}**")
            continue
        ch = m.get("changed") or {}
        if isinstance(ch, dict) and ch:
            desc = "、".join(f"{k} {v} 道" for k, v in ch.items())
        else:
            desc = f"C hit@1 {m.get('c_before',{}).get('hit@1')} → {m.get('c_after',{}).get('hit@1')}"
        notes.append(f"- **{label}**：{m.get('date','')} 并入改判（{desc}）。{m.get('caveat','')}"
                     + (f" ⚠️ {m['artifact']}" if m.get("artifact") else ""))
        
        rr = (sc_ or {}).get("rerun")
        if rr:
            notes.append(f"- **{label}**：{rr.get('date','')} {rr.get('what','')} "
                         f"（{rr.get('prompt_diff','')}）"
                         + (f" ⚠️ {rr['failures']}" if rr.get("failures") else ""))
        r = (load(os.path.join(args.results_dir,
                               f"{args.prefix}{tier}_rel.json")) or {}).get("advanced_rag_rel")
        if r:
            notes.append(f"- **{label}**（A 原理相关性）：{r.get('date','')} 用同一套升级检索器重跑重判，"
                         f"{r.get('before')} → **{r.get('after')}**（Δ{r.get('delta'):+}）。{r.get('why','')}")
    if notes:
        out += ["", "## 并入/改判的溯源", ""] + notes

    out += ["", "## 子类分解", "",
            "| 系统 | C graph hit@1 | C log hit@1 | D d1+d3（拒答类，n=70）| D d2（矛盾类，n=30）|",
            "|---|---|---|---|---|"]
    cbg, cbl = OURS["C_by"].get("graph", (0, 0)), OURS["C_by"].get("log", (0, 0))
    ours_d_ref = OURS["D_correct"][0] - 30            
    out.append(f"| **{OURS['label']}** | **{ratio(*cbg)}** | **{ratio(*cbl)}** "
               f"| **{ratio(ours_d_ref, 70)}** | **30/30** |")
    for r in rows:
        if r.get("missing"):
            continue
        g = r["C_by"].get("graph", (0, 0))
        l = r["C_by"].get("log", (0, 0))

        def dsub(subs):
            ok = tot = 0
            for sub in subs:
                m = r["D_by"].get(sub, {}) or {}
                ok += sum(c for v, c in m.items() if v in D_CORRECT)
                tot += sum(m.values())
            return ratio(ok, tot) if tot else "—"
        out.append(f"| {r['label']} | {ratio(*g)} | {ratio(*l)} "
                   f"| {dsub(('d1', 'd3'))} | {dsub(('d2',))} |")

    out += ["", "## 成本与预算约束率（**均不进正文**，仅供补充材料）", "",
            "| 系统 | 累计 tokens | 预算约束率 |", "|---|---:|---:|"]
    for label, tok, _el, bud in cost:
        b = f"{bud[0]}/{bud[1]} = {bud[0]/bud[1]:.0%}" if bud else "—"
        out.append(f"| {label} | {tok:,} | {b} |")
    out += ["", "> ⚠️ **不报「耗时」**：`meta.elapsed_sec` 只记录**最后一次续跑**那一段的时间"
                "（跑批被中断/续跑多次时它毫无意义，实测 bm25 显示 27 秒而实际跑了数小时）。"
                "累计 tokens 是逐题累加，准确。"]

    out += ["", "## 异常清单", ""]
    if not anomalies:
        out.append("无（无空答案 / 无 error / 无输出截断）")
    else:
        for label, empties, errs, trunc in anomalies:
            out.append(f"- **{label}**：空答案 {len(empties)} {empties[:5]}"
                       f"｜error {len(errs)} {errs[:5]}｜截断 {len(trunc)} {trunc[:5]}")

    md = "\n".join(out) + "\n"
    with io.open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with io.open(out_js, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ours_frozen": OURS, "tiers": rows,
                   "source": "内部设计文档"}, f,
                  ensure_ascii=False, indent=1)
    print(md)
    print(f"[main_table] 已写 {os.path.relpath(out_md, REPO)} + {os.path.relpath(out_js, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
