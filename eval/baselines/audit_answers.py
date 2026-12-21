"""Audit saved answers for truncation, empty output, errors, and missing context."""

import argparse
import io
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = os.path.join(REPO, "eval", "results")
TIERS = ["bm25", "llamaindex", "haystack", "lightrag"]

END_PUNCT = "。！？.!?）)】」》\"'0123456789%℃度条次个万元天分时|g"




CONTAM = ("Connection error", "Traceback", "APIConnectionError", "RateLimitError",
          "openai.", "httpx.", "Timeout", "Error:", "Exception")




DANGLING = "（(【「《[：:、,，;；-–—"


def _strip_refs(text: str) -> str:
    
    t = (text or "").rstrip()
    for marker in ("### References", "### 引用", "References:"):
        k = t.rfind(marker)
        if k != -1:
            return t[:k].rstrip()
    return t


def _strip_tail_noise(text: str) -> str:
    
    t = _strip_refs(text)
    
    
    t = re.sub(r"(\s*[\[【]{1,2}\d+[\]】]{1,2})+\s*$", "", t)
    return t.rstrip("*_`~ \t\r\n")


def ends_cleanly(text: str) -> bool:
    t = _strip_tail_noise(text)
    return bool(t) and t[-1] in END_PUNCT


def dangling(text: str) -> bool:
    
    t = _strip_tail_noise(text)
    return bool(t) and t[-1] in DANGLING


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="main_")
    ap.add_argument("--out", default=os.path.join(RESULTS, "_answer_audit.md"))
    args = ap.parse_args()

    rows, details = [], []
    for tier in TIERS:
        ans_path = os.path.join(RESULTS, f"{args.prefix}{tier}.json")
        dump_path = os.path.join(RESULTS, f"{args.prefix}{tier}_dump.jsonl")
        if not os.path.exists(ans_path):
            rows.append({"tier": tier, "missing": True})
            continue
        d = json.load(io.open(ans_path, encoding="utf-8"))
        items = d.get("items", [])

        
        ctx_by_qid = {}
        if os.path.exists(dump_path):
            for line in io.open(dump_path, encoding="utf-8"):
                if line.strip():
                    try:
                        j = json.loads(line)
                    except Exception:
                        continue
                    ctx_by_qid[j.get("qid")] = j

        ids = [i["id"] for i in items]
        dup = len(ids) - len(set(ids))
        empty = [i["id"] for i in items if not (i.get("answer") or "").strip()]
        errs = [i["id"] for i in items if i.get("error")]
        trunc = [i["id"] for i in items if i.get("gen_finish_reason") == "length"]
        silent = [i["id"] for i in items
                  if (i.get("answer") or "").strip()
                  and i.get("gen_finish_reason") != "length"
                  and len(i["answer"]) > 50
                  and not ends_cleanly(i["answer"])]
        
        cut_at_refs = [i["id"] for i in items
                       if (i.get("answer") or "").strip()
                       and len(_strip_refs(i["answer"])) < 0.5 * len(i["answer"].strip())
                       and i["answer"].strip().endswith(("### References", "References"))]
        contam = [i["id"] for i in items
                  if any(c in (i.get("answer") or "") for c in CONTAM)]
        nocxt = [i["id"] for i in items
                 if (i.get("answer") or "").strip()
                 and ctx_by_qid.get(i["id"], {}).get("ctx_chars", 0) == 0]

        
        by_cls = {}
        for i in items:
            a = (i.get("answer") or "").strip()
            if a:
                by_cls.setdefault(i.get("cls", "?"), []).append(len(a))
        
        
        
        
        
        short = [i["id"] for i in items
                 if (i.get("answer") or "").strip() and len(i["answer"].strip()) < 2]
        dangle = [i["id"] for i in items
                  if (i.get("answer") or "").strip() and len(i["answer"]) > 30
                  and dangling(i["answer"])]

        rows.append({
            "tier": tier, "n": len(items), "dup": dup,
            "empty": len(empty), "err": len(errs), "trunc": len(trunc),
            "silent": len(silent), "cutrefs": len(cut_at_refs), "dangle": len(dangle),
            "contam": len(contam), "nocxt": len(nocxt), "short": len(short),
            "fr": {k: sum(1 for i in items if i.get("gen_finish_reason") == k)
                   for k in sorted({i.get("gen_finish_reason") for i in items},
                                   key=lambda x: str(x))},
            "cls": {k: len(v) for k, v in sorted(by_cls.items())},
            "median": {k: int(statistics.median(v)) for k, v in sorted(by_cls.items())},
        })
        details.append((tier, {"空": empty, "error": errs, "显式截断": trunc,
                               "截在 References 处": cut_at_refs,
                               "疑似静默截断": silent, "悬空结尾": dangle, "污染": contam,
                               "无上下文却有答案": nocxt, "异常短": short}))

    out = ["# 落盘答案审计（截断 / 空 / 错误 / 上下文缺失）", "",
           f"产物前缀 `{args.prefix}` · 生成器 `deepseek-v4-flash`（max_tokens 8000）", "",
           "| 档 | 条数 | 重复id | 空 | error | **显式截断** | 截在Refs处 | **悬空结尾** | 疑似静默截断 | 污染 | 无上下文有答案 | 极短 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r.get("missing"):
            out.append(f"| {r['tier']} | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        out.append(f"| {r['tier']} | {r['n']} | {r['dup']} | {r['empty']} | {r['err']} "
                   f"| **{r['trunc']}** | {r['cutrefs']} | **{r['dangle']}** | {r['silent']} "
                   f"| {r['contam']} | {r['nocxt']} | {r['short']} |")

    out += ["", "## finish_reason 分布", "",
            "| 档 | " + " | ".join(
                sorted({k for r in rows if not r.get("missing") for k in r["fr"]})) + " |",
            "|---|" + "---|" * len({k for r in rows if not r.get("missing")
                                    for k in r["fr"]})]
    for r in rows:
        if r.get("missing"):
            continue
        keys = sorted({k for rr in rows if not rr.get("missing") for k in rr["fr"]})
        out.append(f"| {r['tier']} | " + " | ".join(str(r["fr"].get(k, 0)) for k in keys) + " |")

    out += ["", "## 答案长度（按类，中位数）", "",
            "| 档 | " + " | ".join("A B C D".split()) + " |",
            "|---|---|---|---|---|"]
    for r in rows:
        if r.get("missing"):
            continue
        out.append(f"| {r['tier']} | " + " | ".join(
            str(r["median"].get(c, "—")) for c in "ABCD") + " |")

    out += ["", "## 明细（每类最多列 15 个 id）", ""]
    for tier, groups in details:
        out.append(f"### {tier}")
        for name, ids in groups.items():
            if ids:
                out.append(f"- **{name}**（{len(ids)}）：{', '.join(ids[:15])}"
                           + (" …" if len(ids) > 15 else ""))
        if not any(groups.values()):
            out.append("- 无异常")
        out.append("")

    md = "\n".join(out) + "\n"
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)
    print(f"[audit] 已写 {os.path.relpath(args.out, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
