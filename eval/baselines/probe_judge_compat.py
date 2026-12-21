"""Judge compatibility probe for B-class answers."""

import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

from eval.score_em import score_em, _strip_thousands, _extract_numbers

QUESTIONS = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")
RESULTS = os.path.join(REPO, "eval", "results")




ANSWER_FILES = {
    "naive_rag（文本检索型 → 新档 0/1/2 代理）": "paper_naive_rag_v6.json",
    "text2sql（数据块型 → B 类代理）": "paper_text2sql.json",
    "graphrag（图型 → LightRAG 代理）": "paper_graphrag.json",
}


def load_items(path):
    if not os.path.exists(path):
        return []
    d = json.load(io.open(path, encoding="utf-8"))
    recs = d if isinstance(d, list) else (d.get("results") or d.get("items") or [])
    return [r for r in recs if isinstance(r, dict)]


def occurrences(hay: str, needle: str):
    out, i = [], hay.find(needle)
    while i != -1:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def classify(expected: str, answer: str):
    
    a = _strip_thousands(answer or "")
    e = str(expected)
    hits = occurrences(a, e)
    if hits:
        standalone = None
        embedded = None
        try:
            en = float(e)
        except ValueError:
            en = None
        for i in hits:
            
            lo_d = i
            while lo_d > 0 and (a[lo_d - 1].isdigit() or a[lo_d - 1] == "."):
                lo_d -= 1
            hi_d = i + len(e)
            while hi_d < len(a) and (a[hi_d].isdigit() or a[hi_d] == "."):
                hi_d += 1
            token = a[lo_d:hi_d].strip(".")
            if en is None:
                
                
                
                prev = a[i - 1] if i > 0 else ""
                nxt = a[i + len(e)] if i + len(e) < len(a) else ""
                same_value = not (prev.isdigit() or nxt.isdigit())
            else:
                try:
                    same_value = abs(float(token) - en) < 1e-9
                except ValueError:
                    same_value = False
            lo, hi = max(0, i - 18), min(len(a), i + len(e) + 18)
            if same_value:
                standalone = standalone or a[lo:hi]
            else:
                embedded = embedded or f"…{a[lo:hi]}…（该位置是 {token}）"
        if standalone is not None:
            return True, None, standalone
        return True, "疑似凑巧（每次出现都落在数值不同的更长数字里）", embedded
    
    if "." in e:
        try:
            from eval.score_em import _decimal_places
            en = float(e)
            half = 0.5 * 10 ** (-_decimal_places(e)) + 1e-9
            for v, _u in _extract_numbers(a):
                if abs(v - en) >= half:
                    continue
                if f"{v:g}" == f"{en:g}":
                    return True, None, f"写法不同：答案 {v:g} = gold {en:g}"
                return True, f"按精度命中（差 {abs(v-en):g}）", f"答案里 {v:g} vs gold {en:g}"
        except (ValueError, ZeroDivisionError):
            pass
    return False, None, ""


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="", help="把可疑命中写成人工核对表（md）")
    args_ = ap.parse_args()

    q = yaml.safe_load(io.open(QUESTIONS, encoding="utf-8"))["items"]
    B = {x["id"]: x for x in q if x.get("class") == "B"}
    print(f"B 类题目 {len(B)} 道\n")

    sheet = []
    grand_susp = 0
    for label, fname in ANSWER_FILES.items():
        items = {r["id"]: r for r in load_items(os.path.join(RESULTS, fname)) if r.get("id") in B}
        if not items:
            print(f"== {label} ==\n  未找到答案（{fname}），跳过\n")
            continue
        hit = susp = 0
        susp_samples = []
        for qid, item in sorted(items.items()):
            exp = B[qid].get("expected") or []
            ans = item.get("answer") or ""
            if not exp:
                continue
            
            if not score_em(ans, {"expected": exp}):
                continue
            hit += 1
            flagged = [(e, *classify(e, ans)[1:]) for e in exp if classify(e, ans)[1]]
            if flagged:
                susp += 1
                e, reason, ctx = flagged[0]
                if len(susp_samples) < 5:
                    susp_samples.append((qid, B[qid]["question"][:38], e, reason, ctx[:90]))
                sheet.append({"system": label, "qid": qid, "question": B[qid]["question"],
                              "expected": exp, "reason": reason, "context": ctx,
                              "answer": (ans or "")[:600]})
        print(f"== {label} ==")
        print(f"  B 类 EM: {hit}/{len(items)} = {hit/len(items):.1%} | **可疑命中 {susp}**"
              f"（占命中 {susp/hit:.1%}）" if hit else f"  B 类 EM: 0/{len(items)}")
        for s in susp_samples:
            print(f"    ⚠ {s[0]} {s[1]} | gold={s[2]} | {s[3]}")
            print(f"        …{s[4]}…")
        print()
        grand_susp += susp

    print(f"合计可疑命中 {grand_susp} 条 —— 这是需要人工裁决的最小集合")

    if args_.sheet and sheet:
        with io.open(args_.sheet, "w", encoding="utf-8", newline="\n") as f:
            f.write("# 判分器兼容性探针 —— 人工核对表\n\n")
            f.write(f"生成：{__file__}｜2026-09-14｜B 类全量 389 题，规则判分零 LLM 成本\n\n")
            f.write("**判什么**：`score_em` 的 EM 结论与你的判断是否一致（对/错）。\n")
            f.write("勾「人判」列后回填；分歧题单独标注原因（格式/单位/多值/凑巧/容差）。\n\n")
            f.write(f"共 {len(sheet)} 条可疑命中。\n\n")
            for i, r in enumerate(sheet, 1):
                f.write(f"## {i}. [{r['system']}] {r['qid']}\n\n")
                f.write(f"- **题**：{r['question']}\n")
                f.write(f"- **gold**：`{r['expected']}`\n")
                f.write(f"- **判分器结论**：命中（{r['reason']}）｜片段：`{r['context']}`\n")
                f.write(f"- **答案**（截 600 字）：\n\n```\n{r['answer']}\n```\n")
                f.write(f"- **人判**：☐ 判分器对　☐ 判分器错（原因：______）\n\n")
        print(f"核对表已写：{args_.sheet}（{len(sheet)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
