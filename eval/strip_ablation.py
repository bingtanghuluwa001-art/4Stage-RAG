# -*- coding: utf-8 -*-
"""Context-level stripping ablation for expert graph-structure components."""
import argparse
import collections
import io
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


RULES = [
    ("mermaid", re.compile(r"```mermaid.*?```", re.S)),
    ("[关联:]", re.compile(r"\[关联:[^\]]*\]")),
    ("[异常判定:]", re.compile(r"\[异常判定:[^\]]*\]")),
    ("[异常关键词:]", re.compile(r"\[异常关键词:[^\]]*\]")),
    ("[[wikilink]]", re.compile(r"\[\[[^\]]+\]\]")),
]
KEEP = ["[页面:", "[类型:", "[标签:"]          


def strip_context(text: str):
    
    if not text:
        return text, {}, {}
    out, stats = text, {}
    for name, pat in RULES:
        found = pat.findall(out)
        stats[name] = sum(len(x) for x in found)
        if found:
            out = pat.sub("", out)
    kept = {k: (k in out) for k in KEEP}
    return out, stats, kept


def probe(classes, limit=0):
    
    import yaml
    from src.utils import Config
    from src.retriever import HybridRetriever
    from eval.run_baselines import load_index

    bank = yaml.safe_load(io.open("eval/question_bank/paper_eval_set.yaml",
                                  encoding="utf-8"))["items"]
    qs = sorted([q for q in bank if q["id"][0] in classes], key=lambda q: q["id"])
    if limit:
        qs = qs[:limit]

    config = Config.from_yaml("config.yaml")
    c, g, pm, em = load_index(config)
    r = HybridRetriever(config, c, g, pm, em)
    r.build_bm25_index()

    hit = collections.Counter()          
    chars = collections.Counter()        
    keep_missing = collections.Counter()
    main_hit = 0                         
    any_hit = 0                          
    n = 0
    t0 = time.time()
    MAIN = ("[关联:]", "[异常判定:]", "[异常关键词:]")
    for q in qs:
        res = r.retrieve(q["question"])
        ctx = res.context or res.fallback_context or ""
        _, stats, kept = strip_context(ctx)
        n += 1
        for k, v in stats.items():
            if v > 0:
                hit[k] += 1
            chars[k] += v
        if any(stats.get(k, 0) > 0 for k in MAIN):
            main_hit += 1
        if any(v > 0 for v in stats.values()):
            any_hit += 1
        for k, ok in kept.items():
            if not ok:
                keep_missing[k] += 1
        if n % 30 == 0:
            print("  ...%d/%d  %.0fs" % (n, len(qs), time.time() - t0), flush=True)

    print("\n══ 干预强度体检（%d 题，零成本重放检索）══" % n)
    print("%-16s %12s %14s" % ("成分", "题级覆盖率", "平均剥离字符"))
    for name, _ in RULES:
        print("%-16s %11.0f%% %14.0f" % (name, 100 * hit[name] / max(n, 1),
                                         chars[name] / max(n, 1)))
    print("\n" + "═" * 52)
    print("★ 题级干预覆盖率（主力成分：%s）" % "、".join(MAIN))
    print("   **%.0f%%**（%d/%d 题）   ← 门槛 ≥90%%，低于则本档不成立"
          % (100 * main_hit / max(n, 1), main_hit, n))
    print("   任一元/成分口径：%.0f%%" % (100 * any_hit / max(n, 1)))
    print("\n保留项缺失题数（应为 0，否则剥离过宽）：%s"
          % {k: keep_missing[k] for k in KEEP} if any(keep_missing.values())
          else "保留项缺失题数：无 ✓")
    return hit, chars, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="零成本体检（不生成）")
    ap.add_argument("--classes", nargs="+", default=["C"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.probe:
        probe(args.classes, args.limit)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
