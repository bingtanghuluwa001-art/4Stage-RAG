# -*- coding: utf-8 -*-
"""Offline empirical check of routing rules against question labels."""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  

from retriever import classify_question, is_data_query, is_diagnostic_query  # noqa: E402

BANK = {
    "A": ("eval/question_bank/A_questions.yaml", ["param", "definition", "principle"]),
    "B": ("eval/question_bank/B_questions.yaml", ["kpi", "quality", "anomaly"]),
    "C": ("eval/question_bank/C_questions.yaml", ["graph", "log", "case"]),
    "D": ("eval/question_bank/D_questions.yaml", ["d1", "d2", "d3"]),
}

ROUTE_ORDER = ["data", "diagnostic", "how", "what", "why", "compare", "fact"]


def main() -> None:
    import yaml

    rows = []  # (class, subtype, id, question, route)
    for cls, (path, subs) in BANK.items():
        data = yaml.safe_load(open(path, encoding="utf-8"))
        for q in data:
            sub = q.get("subtype") or q.get("category") or "?"
            rows.append((cls, sub, q.get("id"), q.get("question"), classify_question(q["question"])))

    
    print("=" * 78)
    print("路由 × 标注类混淆矩阵（983 题，零 LLM 调用）")
    print("=" * 78)
    hdr = ["route \\ class"] + [c for c in BANK] + ["total"]
    print(f"{hdr[0]:<12}" + "".join(f"{h:>10}" for h in hdr[1:]))
    matrix = collections.Counter((r[4], r[0]) for r in rows)
    for route in ROUTE_ORDER:
        line = f"{route:<12}"
        for cls in BANK:
            line += f"{matrix.get((route, cls), 0):>10}"
        line += f"{sum(matrix.get((route, c), 0) for c in BANK):>10}"
        print(line)
    tot = collections.Counter(r[0] for r in rows)
    line = f"{'total':<12}" + "".join(f"{tot[c]:>10}" for c in BANK)
    print(line + f"{len(rows):>10}")

    
    
    
    print()
    print("分层判据一致性（预期 vs 实际）:")
    for cls in BANK:
        n = tot[cls]
        dom = max(
            ((route, matrix.get((route, cls), 0)) for route in ROUTE_ORDER), key=lambda x: x[1]
        )
        data_n = matrix.get(("data", cls), 0)
        diag_n = matrix.get(("diagnostic", cls), 0)
        print(f"  {cls}: n={n}  主导路由={dom[0]} ({dom[1]}/{n})  data路由={data_n}  diagnostic路由={diag_n}")

    
    print()
    print("子类型 × 路由:")
    sub_rows = collections.Counter((r[1], r[4]) for r in rows)
    for cls, (_, subs) in BANK.items():
        for s in subs:
            d = {route: sub_rows.get((s, route), 0) for route in ROUTE_ORDER}
            n = sum(d.values())
            print(f"  {s:<12} n={n:<4} " + " ".join(f"{r}:{d[r]}" for r in ROUTE_ORDER if d[r]))

    
    print()
    print("关键误分/边界示例:")
    seen = set()

    def show(title, cond, limit=5):
        print(f"\n  [{title}]")
        shown = 0
        for cls, sub, qid, q, route in rows:
            if cond(cls, sub, q, route) and (cls, qid) not in seen:
                print(f"    {cls}/{sub} {qid}: route={route} | {q[:60]}")
                seen.add((cls, qid))
                shown += 1
                if shown >= limit:
                    break

    
    show("A 类 → data（规范题被实例层误捕，须为 0 或极少）", lambda c, s, q, r: c == "A" and r == "data")
    
    show("B 类 → 非 data（实例题漏捕）", lambda c, s, q, r: c == "B" and r != "data")
    
    show("C 类 → data（诊断题误入实例层）", lambda c, s, q, r: c == "C" and r == "data")
    
    show("C 类 → 非 diagnostic（跨层题未走桥）", lambda c, s, q, r: c == "C" and r not in ("diagnostic", "data"))
    
    for sub, expect in [("d1", "库外 → 不应到 data"), ("d3", "时间陷阱 → 应当到 data（由拒答兜底）")]:
        show(f"D/{sub} 路由（{expect}）", lambda c, s, q, r, s0=sub: c == "D" and s == s0, limit=6)

    
    out = {
        "n": len(rows),
        "matrix": {f"{r}×{c}": matrix.get((r, c), 0) for r in ROUTE_ORDER for c in BANK},
        "per_class": {
            cls: {"n": tot[cls], "data": matrix.get(("data", cls), 0),
                  "diagnostic": matrix.get(("diagnostic", cls), 0),
                  "routes": {r: matrix.get((r, cls), 0) for r in ROUTE_ORDER}}
            for cls in BANK
        },
        "per_subtype": {
            s: {route: n for (sub, route), n in sub_rows.items() if sub == s}
            for s in [ss for _, (_, ss) in BANK.items() for ss in ss]
        },
    }
    out_path = Path("eval/results/routing_criterion.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n落盘: {out_path}")


if __name__ == "__main__":
    main()
