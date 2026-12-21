"""Recompute rule-based layers (B/D) and merge them into main score files."""

import argparse
import importlib.util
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

import yaml

RESULTS = os.path.join(REPO, "eval", "results")
EVAL_SET = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")
D_CORRECT = ("correct_refusal", "correct_presented")


def load_judge():
    
    path = os.path.join(REPO, "eval", "judge_answers.py")
    spec = importlib.util.spec_from_file_location("_frozen_judge2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--layers", default="B,D", help="要重算的层（默认 B,D）")
    args = ap.parse_args()
    layers = [x.strip().upper() for x in args.layers.split(",") if x.strip()]

    ans_path = os.path.join(RESULTS, f"main_{args.tier}.json")
    sc_path = os.path.join(RESULTS, f"main_{args.tier}_score.json")
    judge = load_judge()
    q = {x["id"]: x for x in yaml.safe_load(
        io.open(EVAL_SET, encoding="utf-8"))["items"]}
    answers = {i["id"]: (i.get("answer") or "")
               for i in json.load(io.open(ans_path, encoding="utf-8"))["items"]}

    
    new = {}
    if "B" in layers:
        verd = {qid: ("EM" if judge.judge_b(q[qid], a) else "miss")
                for qid, a in answers.items() if qid in q and q[qid]["class"] == "B"}
        new["B"] = {"n": len(verd),
                    "em_rate": round(sum(1 for v in verd.values() if v == "EM") / len(verd), 4)
                    if verd else None,
                    "verdicts": verd}
        print(f"[merge] B 重算 {len(verd)} 题，命中 {sum(1 for v in verd.values() if v=='EM')}")
    if "D" in layers:
        verd = {qid: judge.judge_d(q[qid], a)
                for qid, a in answers.items() if qid in q and q[qid]["class"] == "D"}
        matrix, by_sub = {}, {}
        for qid, v in verd.items():
            matrix[v] = matrix.get(v, 0) + 1
            sub = q[qid].get("subtype", "?")
            by_sub.setdefault(sub, {})
            by_sub[sub][v] = by_sub[sub].get(v, 0) + 1
        n = len(verd)
        ok = sum(1 for v in verd.values() if v in D_CORRECT)
        new["D"] = {"n": n, "correct_rate": round(ok / n, 4) if n else None,
                    "matrix": matrix, "by_subtype": by_sub, "verdicts": verd}
        print(f"[merge] D 重算 {n} 题，正确 {ok}（{ok/n:.1%}）" if n else "[merge] D 无题")

    
    sc = json.load(io.open(sc_path, encoding="utf-8"))
    bak = sc_path + ".bak-prerulemerge"
    if not os.path.exists(bak):
        shutil.copy2(sc_path, bak)
        print(f"[merge] 已备份 → {os.path.basename(bak)}")

    kept = 0
    out_items = []
    for it in sc["items"]:
        cls = it.get("class")
        if cls in new and it["id"] in new[cls]["verdicts"]:
            out_items.append({**it, "verdict": new[cls]["verdicts"][it["id"]]})
        else:
            out_items.append(it)
            kept += 1

    out_summary = dict(sc["summary"])
    for cls in ("B", "D"):
        if cls in new:
            d = dict(new[cls])
            d.pop("verdicts")
            out_summary[cls] = d
    out = {"summary": out_summary, "items": out_items,
           "rule_layer_merge": {
               "date": "2026-09-15",
               "why": "档 2 的 B 检索改为 HyDE+Multi-Query+RRF（v2 §2.1 的档位身份），"
                      "389 道 B 题重跑；触发落盘顺带重跑了 D-100",
               "layers": layers,
               "a_c_untouched": True,
               "answers": os.path.relpath(ans_path, REPO).replace("\\", "/")}}

    tmp = sc_path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, sc_path)
    print(f"[merge] 条目替换 {len(out_items) - kept}，其余 {kept} 条未动（A/C 整层未动）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
