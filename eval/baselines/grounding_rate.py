"""Rule-based cite-free answer-evidence grounding rate."""

import argparse
import glob
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

from eval.score_em import _extract_numbers, _norm_unit   # noqa: E402

RESULTS = os.path.join(REPO, "eval", "results")


_FULLWIDTH = str.maketrans("０１２３４５６７８９％．－～", "0123456789%.-~")


def norm(s: str) -> str:
    s = (s or "").translate(_FULLWIDTH)
    s = re.sub(r"[～~—－至到]", "-", s)
    s = re.sub(r"(?<=\d)\s+(?=[%℃°a-zA-Z]|\d)", "", s)
    return s


def answer_numbers(answer: str):
    
    out, seen = [], set()
    for v, u in _extract_numbers(norm(answer)):
        u = _norm_unit(u or "")
        if not u and len(f"{v:g}".split(".")[0]) < 3:
            continue                                   
        key = (round(v, 6), u)
        if key in seen:
            continue
        seen.add(key)
        out.append((f"{v:g}{u}", f"{v:g}"))
    return out


def grounded(show: str, value: str, ctx: str) -> bool:
    
    if show and show in ctx:
        return True
    
    for m in re.finditer(re.escape(value), ctx):
        i = m.start()
        prev = ctx[i - 1] if i > 0 else ""
        nxt = ctx[m.end()] if m.end() < len(ctx) else ""
        if not prev.isdigit() and not nxt.isdigit():
            return True
    return False


TIERS = [("0 BM25", "bm25"), ("1 Naive RAG", "llamaindex"),
         ("2 Haystack", "haystack"), ("5 LightRAG", "lightrag")]


C_NODIAG = {"bm25", "llamaindex", "haystack"}


def _last_per_qid(path):
    
    last = {}
    if not os.path.exists(path):
        return last
    for line in io.open(path, encoding="utf-8"):
        if line.strip():
            j = json.loads(line)
            last[j.get("qid")] = j
    return last


def _score(items, ctx):
    
    per_cls, hallu = {}, 0
    n_ans = 0
    for qid, d in ctx.items():
        a = (items.get(qid) or {}).get("answer") or ""
        nums = answer_numbers(a)
        if not nums:
            continue
        n_ans += 1
        c = norm(d.get("context", ""))
        hit = sum(1 for show, val in nums if grounded(show, val, c))
        pc = per_cls.setdefault(d.get("class", "?"), [0, 0, 0, 0])
        pc[0] += hit; pc[1] += len(nums)
        pc[2] += int(hit < len(nums)); pc[3] += 1
        hallu += int(hit < len(nums))
    return per_cls, hallu, n_ans


def run_main_table(out_path="") -> int:
    rows = []
    for label, tier in TIERS:
        ap_ = os.path.join(RESULTS, f"main_{tier}.json")
        if not os.path.exists(ap_):
            continue
        items = {r["id"]: r for r in json.load(io.open(ap_, encoding="utf-8"))["items"]}
        ctx = _last_per_qid(os.path.join(RESULTS, f"main_{tier}_dump.jsonl"))
        if tier in C_NODIAG:
            cp = os.path.join(RESULTS, f"main_{tier}_c_nodiag.json")
            if os.path.exists(cp):
                for r in json.load(io.open(cp, encoding="utf-8"))["items"]:
                    items[r["id"]] = r
                ctx.update(_last_per_qid(
                    os.path.join(RESULTS, f"main_{tier}_c_nodiag_dump.jsonl")))
        per_cls, hallu, n_ans = _score(items, ctx)
        rows.append({"label": label, "tier": tier, "per_cls": per_cls,
                     "hallu": hallu, "n_ans": n_ans})

    def rate(r, cls):
        v = r["per_cls"].get(cls)
        return f"{v[0]/v[1]:.1%}" if v and v[1] else "—"

    def n_cells(r, cls):
        v = r["per_cls"].get(cls)
        return f"{v[0]}/{v[1]}" if v and v[1] else "—"

    L = ["# 答案-证据落地率（cite-free grounding，仅四档基线）", "",
         "> 口径：抽取答案里的「数值+单位」（无单位者须 ≥3 位），看它是否落在"
         "**该题自己 dump 的上下文**里。判分不引第二个 LLM（无翻转、零成本、可复现）。",
         "> ⚠️ **ours 行不在此表** —— ours 的冻结答案产物**没有上下文字段**，仓库里也无任何"
         " ours 逐题 dump（2026-09-17 核实）。要补需零 LLM 重放检索层并核对 `code_state`。",
         "> ⚠️ 三个文本档的 C 列用的是**无图谱语料**那批的答案与上下文（与主表 C 列同源）。", "",
         "| 系统 | A 参数 | B 数据（单列）| C 诊断 | D 拒答 | 全部 | 含未落地数值的答案 |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r["per_cls"]
        allv = [sum(x[0] for x in p.values()), sum(x[1] for x in p.values())]
        allr = f"{allv[0]/allv[1]:.1%}" if allv[1] else "—"
        h = f"{r['hallu']}/{r['n_ans']} = {r['hallu']/r['n_ans']:.0%}" if r["n_ans"] else "—"
        L.append(f"| {r['label']} | {rate(r,'A')} | {rate(r,'B')} | {rate(r,'C')} "
                 f"| {rate(r,'D')} | {allr} | {h} |")
    L += ["", "## 计数明细（落地/总数值）", "",
          "| 系统 | A | B | C | D |", "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {n_cells(r,'A')} | {n_cells(r,'B')} | "
                 f"{n_cells(r,'C')} | {n_cells(r,'D')} |")
    L += ["", "## 两条已知局限（论文须声明）", "",
          "1. 模型**自身知识**给出的正确数值会被判「未落地」——对 RAG 评测这正是要测的"
          "（答案该来自证据），但须声明；",
          "2. **B 类的聚合数值天然不落地**（「数了多少条」是数出来的、不是抄的）"
          "→ B 单列，不与抄写型题混算。", ""]
    md = "\n".join(L) + "\n"
    if out_path:
        with io.open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
    print(md)
    if out_path:
        print(f"[grounding] 已写 {os.path.relpath(out_path, REPO)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=os.path.join(RESULTS, "pilot40_*.json"))
    ap.add_argument("--main-table", action="store_true",
                    help="跑主表四档（用 main_* 产物；C 配无图谱那批）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.main_table:
        return run_main_table(args.out or os.path.join(RESULTS, "grounding_rate.md"))

    print(f"{'系统':12s} {'题数':>4s} {'落地率(全)':>10s} {'落地率(A)':>9s} "
          f"{'落地率(C)':>9s} {'落地率(D)':>9s} {'B(单列)':>8s} {'疑似幻觉答案':>12s}")
    for path in sorted(glob.glob(args.answers)):
        tier = os.path.basename(path).replace("pilot40_", "").replace(".json", "")
        if tier.endswith(("_score", "_rel")):
            continue
        ans = json.load(io.open(path, encoding="utf-8"))
        items = {r["id"]: r for r in (ans.get("items") or ans.get("results") or [])}
        dump = os.path.join(RESULTS, f"tier_{tier}_dump.jsonl")
        if not os.path.exists(dump):
            continue
        per_cls, hallu_ans, tot_ans = _score(items, _last_per_qid(dump))

        def rate(cls):
            v = per_cls.get(cls)
            return f"{v[0]/v[1]:.1%}" if v and v[1] else "—"

        allv = [sum(x[0] for x in per_cls.values()), sum(x[1] for x in per_cls.values())]
        print(f"{tier:12s} {tot_ans:4d} "
              f"{(allv[0]/allv[1] if allv[1] else 0):10.1%} {rate('A'):>9s} "
              f"{rate('C'):>9s} {rate('D'):>9s} {rate('B'):>8s} "
              f"{hallu_ans}/{tot_ans} = {hallu_ans/tot_ans:.0%}" if tot_ans else "")
    print()
    print("读法：落地率 = 答案里的数值能在**给它的上下文**里找到的比例；")
    print("      B 类天然低（计数是数出来的、不是抄的），故单列不作对比。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
