# -*- coding: utf-8 -*-
"""B-class entry/conversion analysis over existing answer artifacts."""
import argparse
import io
import json
import os
import re
import sqlite3
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def norm(s):
    s = str(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return s.rstrip("0").rstrip(".")
    return s


def answer_rows(con, sql, cap=400):
    
    m = re.match(r"(?is)^\s*SELECT\s+(.*?)\s+FROM\s+(\w+)(.*)$", sql)
    if not m:
        return None
    tail = m.group(3)
    where = (tail.split("GROUP BY")[0].split("ORDER BY")[0]
             .split("LIMIT")[0].strip())
    try:
        cur = con.execute("SELECT * FROM %s %s LIMIT %d" % (m.group(2), where, cap))
    except Exception:                                             # noqa: BLE001
        return None
    return cur.fetchall()


def row_in_context(row, records):
    
    vals = [norm(v) for v in row if v not in (None, "", 0.0)]
    vals = [v for v in vals if len(str(v)) >= 3][:4]
    if len(vals) < 2:
        return False
    return any(all(v in rec for v in vals) for rec in records)


def load_eval_set():
    import yaml
    with io.open(os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml"),
                 encoding="utf-8") as f:
        return yaml.safe_load(f)["items"]


def load_ctx(stem):
    ctx = {}
    p = os.path.join(REPO, "eval", "results", "%s_dump.jsonl" % stem)
    with io.open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d.get("class") == "B":
                    ctx[d["qid"]] = d.get("context") or ""
    return ctx


def load_verdict(stem):
    p = os.path.join(REPO, "eval", "results", "%s_score.json" % stem)
    with io.open(p, encoding="utf-8") as f:
        return {i["id"]: i["verdict"] for i in json.load(f)["items"]
                if i["id"].startswith("B-")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    bank = {q["id"]: q for q in load_eval_set() if q["id"].startswith("B-")}
    con = sqlite3.connect("file:%s?mode=ro" % os.path.join(REPO, "data", "baijiu_prod.db"),
                          uri=True)
    ROWS = {k: answer_rows(con, q["sql"]) for k, q in bank.items() if q.get("sql")}
    print("可执行 SQL 的 B 题：%d / %d" % (len(ROWS), len(bank)))

    out = {"tiers": {}}
    lines = []
    for tag, stem in [("bm25", "main_bm25"), ("naive", "main_llamaindex"),
                      ("haystack", "main_haystack")]:
        v, ctx = load_verdict(stem), load_ctx(stem)
        lines.append("== %s" % tag)
        lines.append("%-9s %5s %10s %12s %10s" % ("子类", "n", "平均召回", "召回=0 占比", "答对率"))
        tiersub = {}
        for st in ["kpi", "quality", "anomaly", "ALL"]:
            ids = [k for k in ROWS if st == "ALL" or bank[k].get("subtype") == st]
            rs, zero, ok = [], 0, 0
            for k in ids:
                recs = ctx.get(k, "").split("[来源: ")
                hit = sum(1 for r in ROWS[k] if row_in_context(r, recs))
                rr = hit / max(len(ROWS[k]), 1)
                rs.append(rr)
                zero += (hit == 0)
                ok += (v.get(k) == "EM")
            n = len(ids)
            tiersub[st] = {"n": n, "mean_recall": round(sum(rs) / max(n, 1), 4),
                           "zero_recall_rate": round(zero / max(n, 1), 4),
                           "em_rate": round(ok / max(n, 1), 4)}
            lines.append("%-9s %5d %9.0f%% %11.0f%% %9.0f%%"
                         % (st, n, 100 * tiersub[st]["mean_recall"],
                            100 * tiersub[st]["zero_recall_rate"],
                            100 * tiersub[st]["em_rate"]))
        out["tiers"][tag] = tiersub
        lines.append("")

    
    v, ctx = load_verdict("main_llamaindex"), load_ctx("main_llamaindex")
    bins = [(0, 0), (0.0001, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01)]
    labels = ["召回 = 0", "0–10%", "10–50%", "50–90%", ">90%"]
    curve = []
    for (lo, hi), lab in zip(bins, labels):
        ids = []
        for k in ROWS:
            recs = ctx.get(k, "").split("[来源: ")
            hit = sum(1 for r in ROWS[k] if row_in_context(r, recs))
            rr = hit / max(len(ROWS[k]), 1)
            if lo <= rr < hi or (lo == 0 and hi == 0 and rr == 0):
                ids.append(k)
        n = len(ids)
        ok = sum(1 for k in ids if v.get(k) == "EM")
        curve.append({"bin": lab, "n": n,
                      "em_rate": round(ok / n, 4) if n else None})
    out["recall_to_em"] = curve
    lines.append("== 入口→转化曲线（naive 档，按题级召回分桶）")
    lines.append("%-10s %5s %10s" % ("召回桶", "n", "答对率"))
    for c in curve:
        lines.append("%-10s %5d %9s" % (c["bin"], c["n"],
                                        "—" if c["em_rate"] is None else "%.0f%%" % (100 * c["em_rate"])))

    
    
    
    
    
    
    #
    
    
    
    
    
    FULL = {k: answer_rows(con, bank[k]["sql"], cap=10 ** 6) for k in ROWS}
    SIZE = {k: len(FULL[k]) for k in ROWS}
    v, ctx = load_verdict("main_llamaindex"), load_ctx("main_llamaindex")
    RR, ZERO = {}, {}
    for k in ROWS:
        recs = ctx.get(k, "").split("[来源: ")
        hit = sum(1 for r in FULL[k] if row_in_context(r, recs))
        RR[k] = hit / max(len(FULL[k]), 1)
        ZERO[k] = hit == 0
    CUTS = [("1 行", 1, 1), ("2–10 行", 2, 10), ("11–50 行", 11, 50),
            ("51–500 行", 51, 500), (">500 行", 501, 10 ** 9)]
    mids = [k for k in ROWS if bank[k].get("subtype") in ("quality", "anomaly") and SIZE[k] > 0]
    buckets = []
    for lab, lo, hi in CUTS:
        ids = [k for k in mids if lo <= SIZE[k] <= hi]
        n = len(ids)
        buckets.append({
            "bucket": lab, "n": n,
            "mean_recall": round(sum(RR[k] for k in ids) / n, 4) if n else None,
            "zero_recall_rate": round(sum(ZERO[k] for k in ids) / n, 4) if n else None,
            "em_rate": round(sum(1 for k in ids if v.get(k) == "EM") / n, 4) if n else None})
    out["rowset_size_buckets"] = {
        "scope": "quality + anomaly（聚合类子题；kpi 为单值查值，容量与它无关）",
        "tier": "naive",
        "rowset_size": "真实规模（不套用召回计算的 400 行上限；召回与零召回率同样按全量算）",
        "excluded_empty_rowset": sum(1 for k in ROWS
                                     if bank[k].get("subtype") in ("quality", "anomaly")
                                     and SIZE[k] == 0),
        "n_total": len(mids),
        "buckets": buckets}
    lines.append("")
    lines.append("== 容量控制分桶（naive 档；quality + anomaly，n=%d）" % len(mids))
    lines.append("%-10s %5s %10s %12s %10s" % ("答案行集", "n", "平均召回", "召回=0 占比", "答对率"))
    for b in buckets:
        if not b["n"]:
            continue
        lines.append("%-10s %5d %9.0f%% %11.0f%% %9.0f%%"
                     % (b["bucket"], b["n"], 100 * b["mean_recall"],
                        100 * b["zero_recall_rate"], 100 * b["em_rate"]))

    text = "\n".join(lines)
    print(text)
    if args.json:
        with io.open(args.json, "w", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=1))
        print("\n→ " + args.json)


if __name__ == "__main__":
    main()
