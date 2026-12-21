"""Merge C-class regrade results from the no-graph corpus run."""

import argparse
import io
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = os.path.join(REPO, "eval", "results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--new-c", required=True, help="无图谱语料重判的 C-only score 文件")
    ap.add_argument("--score", default="", help="主判分文件（默认 main_<tier>_score.json）")
    args = ap.parse_args()

    score_path = args.score or os.path.join(RESULTS, f"main_{args.tier}_score.json")
    new_path = args.new_c if os.path.isabs(args.new_c) else os.path.join(REPO, args.new_c)

    old = json.load(io.open(score_path, encoding="utf-8"))
    new = json.load(io.open(new_path, encoding="utf-8"))

    new_c = {i["id"]: i for i in new["items"] if i.get("class") == "C"}
    if not new_c:
        print("[merge] 新文件里没有 C 条目，终止")
        return 1

    
    bak = score_path + ".bak-preregrade"
    if not os.path.exists(bak):
        shutil.copy2(score_path, bak)
        print(f"[merge] 已备份 → {os.path.basename(bak)}")

    
    kept, replaced = 0, 0
    out_items = []
    for it in old["items"]:
        if it.get("class") == "C" and it["id"] in new_c:
            out_items.append(new_c[it["id"]])
            replaced += 1
        else:
            out_items.append(it)
            kept += 1

    old_c = old.get("summary", {}).get("C", {})
    out_summary = dict(old["summary"])
    out_summary["C"] = new["summary"]["C"]          
    out = {"summary": out_summary, "items": out_items,
           "c_regrade": {
               "date": "2026-09-15",
               "why": "C 类公平性修复：语料剔除 diagnostics 图谱页后重跑重判",
               "corpus": "eval/baselines/_corpus/corpus_v2_nodiag.jsonl（140 页）",
               "index": "./baseindex_nodiag/",
               "new_c_file": os.path.relpath(new_path, REPO).replace("\\", "/"),
               "c_before": {"hit@1": old_c.get("graph_log_hit@1"),
                            "hit@3": old_c.get("graph_log_hit@3")},
               "c_after": {"hit@1": new["summary"]["C"].get("graph_log_hit@1"),
                           "hit@3": new["summary"]["C"].get("graph_log_hit@3")},
               "a_b_d_untouched": True}}

    tmp = score_path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, score_path)

    print(f"[merge] C 条目替换 {replaced} 条，其余 {kept} 条未动")
    print(f"[merge] C hit@1 {old_c.get('graph_log_hit@1')} → "
          f"{new['summary']['C'].get('graph_log_hit@1')}")
    print(f"[merge] C hit@3 {old_c.get('graph_log_hit@3')} → "
          f"{new['summary']['C'].get('graph_log_hit@3')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
