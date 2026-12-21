"""Compliance checks for independent baseline implementations."""

import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

CORPUS = os.path.join(HERE, "_corpus", "corpus_v1.jsonl")
BASEINDEX = "./baseindex"

SCRIPTS = ["build_bm25.py", "build_llamaindex.py", "build_haystack.py"]


FORBIDDEN_COMPONENTS = [
    r"small[_-]?to[_-]?large", r"\brerank\b", r"type_bias", r"table_bonus",
    r"reject_threshold", r"graph_expand", r"phenomenon", r"causal",
    r"src\.retriever", r"src\.reranker", r"src\.qa_engine",
]

FORBIDDEN_LEAK = [r"question_bank", r"paper_eval_set", r"gold\b", r"C_questions", r"A_questions"]


ALLOW_LINE_HINTS = ("deviations", "不做", "未做", "不得", "禁止", "✗", "属 ours", "均为 ours",
                    "不 import", "不读", "泄漏防御", "严禁", "不得借用")


def scan_script(path: str) -> list[tuple[str, int, str]]:
    hits = []
    for i, line in enumerate(io.open(path, encoding="utf-8"), 1):
        s = line.strip()
        if s.startswith("#") or any(h in line for h in ALLOW_LINE_HINTS):
            continue
        low = line.lower()
        for pat in FORBIDDEN_COMPONENTS + FORBIDDEN_LEAK:
            if re.search(pat, low):
                hits.append((os.path.basename(path), i, s[:100]))
                break
    return hits


def load_pages(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    print("=" * 72)
    print("A. 静态禁项扫描（建库脚本）")
    print("=" * 72)
    ok_a = True
    for s in SCRIPTS:
        p = os.path.join(HERE, s)
        if not os.path.exists(p):
            print(f"  ✗ 缺脚本 {s}")
            ok_a = False
            continue
        hits = scan_script(p)
        if hits:
            ok_a = False
            print(f"  ✗ {s}: {len(hits)} 处命中")
            for h in hits[:5]:
                print(f"      L{h[1]}: {h[2]}")
        else:
            print(f"  ✅ {s} 零命中")

    print()
    print("=" * 72)
    print("B. 产物一致性")
    print("=" * 72)
    corpus = load_pages(CORPUS)
    corpus_ids = {r["page_id"] for r in corpus}
    meta = json.load(io.open(os.path.join(HERE, "_corpus", "corpus_v1.meta.json"), encoding="utf-8"))
    print(f"  语料: {len(corpus)} 页 / {meta['total_chars']} 字符 / {meta['content_hash'][:22]}…")

    ok_b = True
    artifacts = {
        "bm25": os.path.join(BASEINDEX, "bm25", "pages.jsonl"),
        "llamaindex": os.path.join(BASEINDEX, "llamaindex", "chunks.jsonl"),
        "haystack": os.path.join(BASEINDEX, "haystack", "chunks.jsonl"),
    }
    for tier, path in artifacts.items():
        rows = load_pages(path)
        if not rows:
            print(f"  ✗ {tier}: 产物缺失 {path}")
            ok_b = False
            continue
        ids = {r["page_id"] for r in rows}
        outside = ids - corpus_ids
        cover = len(ids) / len(corpus)
        flag = "✅" if (not outside and cover == 1.0) else "✗"
        if flag == "✗":
            ok_b = False
        print(f"  {flag} {tier}: {len(rows)} 条 / 覆盖 {cover:.1%} / "
              f"越界 page_id {len(outside)}")
        if outside:
            print(f"      越界样例: {sorted(outside)[:3]}")

    
    print()
    print("=" * 72)
    print("C. 各档切块独立性（不得逐字节相同）")
    print("=" * 72)
    import hashlib
    sigs = {}
    for tier, path in artifacts.items():
        rows = load_pages(path)
        h = hashlib.sha256()
        for r in rows:
            h.update(r["text"].encode("utf-8")); h.update(b"\x00")
        sigs[tier] = h.hexdigest()[:16]
        print(f"  {tier}: {sigs[tier]}")
    uniq = len(set(sigs.values()))
    ok_c = uniq == len(sigs)
    print(f"  {'✅ 三档互异' if ok_c else '✗ 有档位切块完全相同'}")

    print()
    all_ok = ok_a and ok_b and ok_c
    print("=" * 72)
    print(f"结论: {'✅ 全部通过' if all_ok else '✗ 存在未通过项'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
