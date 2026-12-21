"""Cross-judge C-class answers with Qwen/GLM."""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml
from openai import OpenAI
import httpx

from eval.judge_answers import judge_c_llm
import eval.judge_answers as ja

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")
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
    client = OpenAI(api_key=key, base_url=base,
                    timeout=httpx.Timeout(90.0, connect=10.0), max_retries=2)
    return client, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["qwen", "glm"], default="qwen")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--out", default="eval/results/m1s100_c_cross.json")
    args = ap.parse_args()

    load_env()
    ja.JUDGE_VOTES = args.votes
    client, model = make_client(args.judge)

    bank = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))["items"]
    q_by_id = {q["id"]: q for q in bank}

    items_out = []
    summary = {}
    for m in MODELS:
        data = json.load(io.open(ANSWER.format(m), encoding="utf-8"))
        cs = [x for x in data["items"] if str(x["id"]).startswith("C-")]
        n = h1 = h3 = pf = 0
        for it in cs:
            q = q_by_id.get(it["id"])
            if not q:
                raise KeyError(it["id"])
            r = judge_c_llm(client, model, q, it.get("answer") or "")
            rec = {
                "model": m,
                "id": it["id"],
                "hit@1": bool(r.get("hit@1")),
                "hit@3": bool(r.get("hit@3")),
                "votes": r.get("votes"),
                "vote_margin": r.get("vote_margin"),
                "parse_fail": r.get("parse_fail", 0),
                "judge_raw": r.get("judge_raw"),
            }
            items_out.append(rec)
            n += 1
            h1 += int(rec["hit@1"])
            h3 += int(rec["hit@3"])
            pf += int(rec["parse_fail"] or 0)
        summary[m] = {
            "n": n,
            "hit@1": round(h1 / n, 4) if n else None,
            "hit@3": round(h3 / n, 4) if n else None,
            "parse_fail": pf,
        }
        print(f"{m}: n={n} hit@1={summary[m]['hit@1']} "
              f"hit@3={summary[m]['hit@3']} parse_fail={pf}")

    out = {
        "meta": {
            "judge": args.judge,
            "model": model,
            "votes": args.votes,
            "date": "2026-10-25",
            "answer_files": [ANSWER.format(m) for m in MODELS],
        },
        "summary": summary,
        "items": items_out,
    }
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"写出 {args.out}")


if __name__ == "__main__":
    main()
