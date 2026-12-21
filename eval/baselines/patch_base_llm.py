"""Retry empty answers for the base_llm control."""

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml


env_file = os.path.join(REPO, ".env")
if os.path.exists(env_file):
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        for line in io.open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ[k.strip()] = v.strip()

from src.utils import Config  # noqa: E402

OLD_FILE = "eval/results/paper_base_llm.json"
Q_FILE = "eval/question_bank/paper_eval_set.yaml"
OUT_FILE = "eval/results/paper_base_llm_v2.json"
REPORT_FILE = "eval/results/paper_base_llm_v2_patch_report.json"

SYSTEM_PROMPT = None          
MAX_TOKENS = 8000             
TEMPERATURE = 0.3


def build_client(config):
    from openai import OpenAI
    import httpx
    return OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or config.llm.api_key,
                  base_url=config.llm.base_url,
                  timeout=httpx.Timeout(180.0, connect=10.0), max_retries=2)


def answer(client, model, question):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
    )
    ch = resp.choices[0]
    return {
        "answer": ch.message.content or "",
        "tokens_used": {"total": getattr(resp.usage, "total_tokens", 0)} if resp.usage else {},
        "finish_reason": ch.finish_reason,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="只补跑前 N 条空答案（冒烟）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=OUT_FILE)
    args = ap.parse_args()

    config = Config.from_yaml(os.path.join(REPO, "config.yaml"))

    old = json.load(io.open(os.path.join(REPO, OLD_FILE), encoding="utf-8"))
    old_by_id = {i["id"]: i for i in old["items"]}
    qdata = yaml.safe_load(io.open(os.path.join(REPO, Q_FILE), encoding="utf-8"))
    questions = qdata["items"] if isinstance(qdata, dict) else qdata

    todo, reused = [], []
    for q in questions:
        qid = q["id"]
        o = old_by_id.get(qid)
        ans = (o or {}).get("answer") or ""
        if ans.strip():
            reused.append(qid)
        else:
            todo.append({"id": qid, "question": q["question"],
                         "old_answer": ans, "old_error": (o or {}).get("error")})
    print(f"题集 {len(questions)} · 复用 {len(reused)} · 待补跑 {len(todo)}")
    if args.dry_run:
        return
    if args.limit:
        todo = todo[:args.limit]
        print(f"--limit → 补跑 {len(todo)}")

    from openai import OpenAI  # noqa
    client = build_client(config)
    model = config.llm.model
    t0 = time.time()
    patched, errors = {}, []

    def work(t, idx):
        for attempt in range(3):
            try:
                r = answer(client, model, t["question"])
                if (r["answer"] or "").strip():
                    return t["id"], r
                last = f"empty(finish={r.get('finish_reason')})"
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(2 * (attempt + 1))
        return t["id"], {"answer": "", "tokens_used": {}, "error": last}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, (qid, r) in enumerate(ex.map(lambda p: work(*p),
                                            [(t, i) for i, t in enumerate(todo, 1)]), 1):
            patched[qid] = r
            if r.get("error"):
                errors.append({"id": qid, "error": r["error"]})
            print(f"[{n}/{len(todo)}] {qid} {len((r.get('answer') or ''))}字 "
                  f"{'ERR ' + r['error'] if r.get('error') else ''}", flush=True)

    
    items, report = [], []
    for q in questions:
        qid = q["id"]
        if qid in patched:
            p = patched[qid]
            items.append({"id": qid, "question": q["question"],
                          "answer": p["answer"], "tokens_used": p.get("tokens_used", {})})
            if p.get("error"):
                items[-1]["error"] = p["error"]
            report.append({"id": qid, "src": "2026-09-14-patch",
                           "finish_reason": p.get("finish_reason"),
                           "chars": len(p["answer"]), "error": p.get("error")})
        else:
            o = old_by_id[qid]
            items.append({"id": qid, "question": q["question"],
                          "answer": o["answer"], "tokens_used": o.get("tokens_used", {})})
            report.append({"id": qid, "src": "2026-08-25-reused", "chars": len(o["answer"])})

    meta = {"system": "base_llm", "model": model, "question_file": Q_FILE,
            "date": "2026-09-14", "n": len(items),
            "base_batch": {"file": OLD_FILE, "date": old.get("meta", {}).get("date"),
                           "reused": len(reused)},
            "patch_batch": {"n": len(patched), "messages": "user-only (no system prompt)",
                            "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                            "elapsed_s": round(time.time() - t0, 1)},
            "note": "补跑仅填补 08-25 批次因 reasoning 烧光 max_tokens=2000 产生的空答案；"
                    "prompt 形态与温度与旧批一致，唯一差异为 max_tokens 上限"}
    out_path = os.path.join(REPO, args.out)
    with io.open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": items}, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(REPO, REPORT_FILE), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": report}, f, ensure_ascii=False, indent=1)

    empt = sum(1 for i in items if not (i.get("answer") or "").strip())
    print(f"\n落盘 {out_path}")
    print(f"合并后 {len(items)} 题 · 仍空 {empt} · 补跑报错 {len(errors)} · "
          f"耗时 {meta['patch_batch']['elapsed_s']}s")
    if errors:
        print("报错题:", [e["id"] for e in errors][:20])


if __name__ == "__main__":
    main()
