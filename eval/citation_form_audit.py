# -*- coding: utf-8 -*-
"""Audit citation form (L1-L5) from existing answer artifacts."""
import argparse
import collections
import io
import json
import os
import pickle
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

RESULTS = os.path.join(REPO, "eval", "results")


SOURCES = {
    "ours": {
        "A": "eval/results/_ours_AD_frozen.json",
        "D": "eval/results/_ours_AD_frozen.json",
        "C": "eval/results/_clean144.json",
        "B": "eval/results/paper_ours_v7.json",
    },
    "bm25": {
        "A": "eval/results/main_bm25.json",
        "B": "eval/results/main_bm25.json",
        "D": "eval/results/main_bm25.json",
        "C": "eval/results/main_bm25_c_nodiag.json",
    },
    "naive": {
        "A": "eval/results/main_llamaindex.json",
        "B": "eval/results/main_llamaindex.json",
        "D": "eval/results/main_llamaindex.json",
        "C": "eval/results/main_llamaindex_c_nodiag.json",
    },
    "haystack": {
        "A": "eval/results/main_haystack.json",
        "B": "eval/results/main_haystack.json",
        "D": "eval/results/main_haystack.json",
        "C": "eval/results/main_haystack_c_nodiag.json",
    },
    "lightrag": {
        "A": "eval/results/main_lightrag.json",
        "B": "eval/results/main_lightrag.json",
        "D": "eval/results/main_lightrag.json",
        "C": "eval/results/main_lightrag.json",
    },
    "base_llm": {
        "A": "eval/results/main_base_llm.json",
        "B": "eval/results/main_base_llm.json",
        "C": "eval/results/main_base_llm.json",
        "D": "eval/results/main_base_llm.json",
    },
}

RE_WIKILINK = re.compile(r"\[\[([^\]]+)\]\]")
RE_ROWANCHOR = re.compile(r"\[数据表[:：]")
RE_STD = re.compile(r"STD-[\w\-/]{4,18}")
RE_AUTHOR = re.compile(r"[（(][一-龥]{2,4}(?:等)?[\s，,]*20\d{2}")
RE_BOOK = re.compile(r"《[^》]{2,20}》")


RE_FILEREF = re.compile(r"([\w\-.一-龥]{2,60}\.md)")
RE_REFSEC = re.compile(r"###\s*References|来源[：:]")

TIERS = ["L1", "L2", "L3", "L4", "L5"]
TIER_LABEL = {
    "L1": "L1 页面路径级",
    "L2": "L2 行级锚点",
    "L3": "L3 标准编号",
    "L4": "L4 文献/作者",
    "L5": "L5 无可核验引用",
}


def load_meta():
    with open(os.path.join(REPO, "data", "page_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    
    stem2pid = {}
    for pid in meta:
        base = os.path.basename(pid).strip()
        stem2pid.setdefault(base, pid)
        stem2pid.setdefault(base + ".md", pid)
    return meta, stem2pid


def resolve(link: str, meta: dict):
    
    raw = link.strip()
    
    raw = raw.split("|")[0].strip()
    if raw in meta:
        return raw, "裸路径"
    if raw.startswith("10.wiki/") and raw[len("10.wiki/"):] in meta:
        return raw[len("10.wiki/"):], "带前缀"
    m = re.match(r"^.*?10\.wiki/(.+)$", raw)
    if m and m.group(1) in meta:
        return m.group(1), "带前缀"
    return None, "不可解析"


def classify(answer: str, meta: dict, stem2pid: dict):
    
    a = answer or ""
    detail = collections.Counter()
    forms = collections.Counter()
    pages = set()

    for link in RE_WIKILINK.findall(a):
        pid, form = resolve(link, meta)
        forms[form] += 1
        if pid:
            pages.add(pid)

    
    file_refs = RE_FILEREF.findall(a)
    for fname in file_refs:
        pid = stem2pid.get(fname) or stem2pid.get(os.path.basename(fname).strip())
        if pid:
            pages.add(pid)
            forms["文件名→页面"] += 1
        else:
            forms["文件名未映射"] += 1

    if RE_ROWANCHOR.search(a):
        detail["L2"] += 1
    if RE_STD.findall(a):
        detail["L3"] += 1
    
    if RE_AUTHOR.findall(a) or RE_BOOK.findall(a) or file_refs or RE_REFSEC.search(a):
        detail["L4"] += 1

    if pages:
        top = "L1"
    elif detail["L2"]:
        top = "L2"
    elif detail["L3"]:
        top = "L3"
    elif detail["L4"]:
        top = "L4"
    else:
        top = "L5"
    return top, detail, forms, pages


def read_items(path: str):
    p = os.path.join(REPO, path)
    if not os.path.exists(p):
        return None
    with io.open(p, encoding="utf-8") as f:
        return json.load(f).get("items", [])


def audit():
    meta, stem2pid = load_meta()
    out = {"tiers": TIERS, "tier_label": TIER_LABEL, "systems": {}}

    for system, per_class in SOURCES.items():
        cache = {}
        entry = {}
        for cls, path in per_class.items():
            if path not in cache:
                cache[path] = read_items(path)
            items = cache[path]
            if items is None:
                entry[cls] = {"error": "文件缺失: " + path}
                continue
            sub = [i for i in items if str(i.get("id", "")).startswith(cls + "-")]
            
            dist = collections.Counter()
            forms = collections.Counter()
            n_pages_total = 0
            for i in sub:
                top, detail, f, pages = classify(i.get("answer", ""), meta, stem2pid)
                dist[top] += 1
                forms.update(f)
                n_pages_total += len(pages)
            n = len(sub)
            entry[cls] = {
                "n": n,
                "dist": {t: dist.get(t, 0) for t in TIERS},
                "rate": {t: round(dist.get(t, 0) / n, 4) if n else None for t in TIERS},
                "form": dict(forms),
                "resolvable_pages_total": n_pages_total,
                "source": path,
            }
        out["systems"][system] = entry
    return out


def faithfulness_prefix_sensitivity(meta):
    
    from eval.metrics_trust import faithfulness as fz
    import yaml
    with io.open(os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml"),
                 encoding="utf-8") as f:
        bank = yaml.safe_load(f)
    q_by_id = {it["id"]: it for it in bank["items"]}

    items = read_items("eval/results/_ours_AD_frozen.json")
    res = {}
    res["frozen"] = fz(items, q_by_id).get("A_ref_support")

    
    patched = []
    for it in items:
        a = it.get("answer") or ""
        def _fix(m):
            pid, form = resolve(m.group(1), meta)
            return "[[%s]]" % pid if pid else m.group(0)
        a2 = RE_WIKILINK.sub(_fix, a)
        patched.append({**it, "answer": a2})
    res["prefix_normalized"] = fz(patched, q_by_id).get("A_ref_support")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    meta, _stem2pid = load_meta()
    res = audit()
    sens = faithfulness_prefix_sensitivity(meta)
    res["faithfulness_prefix_sensitivity"] = sens

    lines = []
    for cls in ["A", "C", "B", "D"]:
        lines.append("")
        lines.append("══ %s 类 · 每题最高引用层级（%%） ══" % cls)
        lines.append("%-9s %5s | %s" % ("系统", "n", "  ".join("%-6s" % t for t in TIERS)))
        for system, entry in res["systems"].items():
            e = entry.get(cls)
            if not e or "error" in e:
                lines.append("%-9s   ---" % system)
                continue
            pct = "  ".join("%5.1f " % (100 * (e["rate"][t] or 0)) for t in TIERS)
            lines.append("%-9s %5d | %s" % (system, e["n"], pct))
        lines.append("--- 明细（原始标记计数 / 可解析页总数）---")
        for system, entry in res["systems"].items():
            e = entry.get(cls)
            if not e or "error" in e:
                continue
            lines.append("  %-9s %s | 可解析页总引用 %d | 来源 %s"
                         % (system, e["form"], e["resolvable_pages_total"], e["source"]))

    lines.append("")
    lines.append("══ 冻结忠实度度量的前缀敏感性（A 类）══")
    for k, v in sens.items():
        lines.append("  %-20s %s" % (k, v))

    text = "\n".join(lines)
    print(text)
    if args.json:
        with io.open(args.json, "w", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False, indent=1))
        print("\n→ " + args.json)


if __name__ == "__main__":
    main()
