"""Cross-judge A-rel answers with Qwen/GLM."""
import argparse
import io
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml
from openai import OpenAI
import httpx

from eval.judge_relevance import judge_once, _spearman

EVAL_SET = ".scratch/m1_100_arel_eval.yaml"
MODELS = ["deepseek", "qwen", "glm"]
ANSWER = "eval/results/m1s100_ours_{}.json"


def load_env():
    p = os.path.join(REPO, ".env")
    if not os.path.exists(p):
        return
    for line in io.open(p, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def make_client(judge):
    if judge == "qwen":
        key = os.getenv("DASHSCOPE_API_KEY")
        base = os.getenv("DASHSCOPE_BASE_URL",
                         "https://dashscope.aliyuncs.com/compatible-mode/v1")
        model = os.getenv("QWEN_MODEL", "qwen-plus")
    elif judge == "glm":
        key = os.getenv("GLM_API_KEY")
        base = os.getenv("GLM_BASE_URL",
                         "https://open.bigmodel.cn/api/paas/v4")
        model = os.getenv("GLM_MODEL", "glm-4-plus")
    else:
        raise ValueError(judge)
    if not key:
        raise RuntimeError(f"{judge} API key 未在 .env 中找到")
    return OpenAI(api_key=key, base_url=base,
                  timeout=httpx.Timeout(90.0, connect=10.0),
                  max_retries=2), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["qwen", "glm"], default="qwen")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or f"eval/results/m1s100_arel_cross_{args.judge}.json"

    load_env()
    client, model = make_client(args.judge)
    bank = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))["items"]

    items, flagged = [], []
    for m in MODELS:
        ans = json.load(io.open(ANSWER.format(m), encoding="utf-8"))
        by_id = {x["id"]: x for x in ans["items"]}
        for q in bank:
            a = (by_id.get(q["id"]) or {}).get("answer", "") or ""
            j1, r1 = judge_once(client, model, q["question"], a, 0.3)
            j2, r2 = judge_once(client, model, q["question"], a, 0.7)
            avg = round((j1 + j2) / 2, 1) if (j1 is not None and j2 is not None) else None
            flag = bool(j1 is not None and j2 is not None and abs(j1 - j2) >= 2)
            if flag:
                flagged.append(f"{m}:{q['id']}")
            items.append({
                "model": m, "id": q["id"], "subtype": q.get("subtype"),
                "question": q["question"], "answer": a,
                "j1_t03": j1, "j2_t07": j2, "avg": avg,
                "j1_reason": r1, "j2_reason": r2, "flagged": flag,
            })
        print(f"{m} done", flush=True)

    avgs = [x["avg"] for x in items if x["avg"] is not None]
    j1s = [x["j1_t03"] for x in items if x["j1_t03"] is not None]
    j2s = [x["j2_t07"] for x in items if x["j2_t07"] is not None]
    summary = {
        "n": len(items),
        "mean": round(statistics.mean(avgs), 3) if avgs else None,
        "std": round(statistics.pstdev(avgs), 3) if avgs else None,
        "temp_spearman_rho": _spearman(j1s, j2s),
        "flagged": len(flagged),
        "flagged_ids": flagged,
    }
    out = {
        "meta": {"judge": args.judge, "model": model, "temps": [0.3, 0.7],
                 "date": "2026-10-25", "eval_set": EVAL_SET},
        "summary": summary,
        "items": items,
    }
    with io.open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"写出 {out_path}")


if __name__ == "__main__":
    main()
