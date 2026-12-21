"""Refusal threshold sweep experiment."""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

from src.utils import Config
from eval.run_baselines import load_index
from src.retriever import HybridRetriever

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")
THRESHOLDS = [0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72]


def main():
    cfg = Config.from_yaml("config.yaml")
    collection, graph, page_meta, embedder = load_index(cfg)

    data = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))
    items = data["items"]

    
    
    
    out = os.path.join(HERE, "results", "reject_threshold_sweep.json")
    results = []
    print()
    print(f"{'阈值':<6} {'触发率':<8} {'域外捕获':<9} {'域外漏网':<8} "
          f"{'误伤A/B/C':<10} {'误伤d2':<7} 说明")
    for t in THRESHOLDS:
        cfg.retrieval.reject_threshold = t
        r = HybridRetriever(cfg, collection, graph, page_meta, embedder)
        r.build_bm25_index()
        trig = []
        for i, q in enumerate(items, 1):
            res = r.retrieve(q["question"])
            if res.fallback:
                trig.append({
                    "id": q["id"], "class": q.get("class"),
                    "subtype": q.get("subtype"),
                    "expect_refusal": bool((q.get("gold") or {}).get("expected_refusal", False)),
                    "reason": res.fallback_reason,
                })
        n = len(trig)
        pos = sum(1 for x in trig if x["expect_refusal"])
        miss = 40 - pos  
        mis_abc = sum(1 for x in trig if x["class"] in ("A", "B", "C"))
        mis_d2 = sum(1 for x in trig if x["class"] == "D" and not x["expect_refusal"])
        cur = "← 当前" if t == 0.68 else ""
        print(f"{t:<6.2f} {n/len(items):<8.1%} {pos:<9} {miss:<8} "
              f"{mis_abc:<10} {mis_d2:<7} {cur}")
        results.append({"threshold": t, "triggered": n, "trigger_rate": n / len(items),
                        "domain_caught": pos, "domain_missed": miss,
                        "false_abc": mis_abc, "false_d2": mis_d2})
        if t != THRESHOLDS[-1]:
            print(f"  （阈值 {t} 完成，继续...）", flush=True)

    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
