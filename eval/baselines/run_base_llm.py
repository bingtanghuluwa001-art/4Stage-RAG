"""Run the base_llm (non-RAG) control on the full question set."""

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)          
os.chdir(REPO)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import yaml


SYSTEM_PROMPT = "你是白酒酿造领域的问答助手，直接回答问题。"
USER_TEMPLATE = """【问题】
{question}

【要求】直接回答问题；涉及数值时给出具体数字。"""

GEN_MODEL = "deepseek-v4-flash"
TEMPERATURE = 0.3
MAX_TOKENS = 8000
QUESTIONS = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")
OUT = os.path.join(REPO, "eval", "results", "main_base_llm.json")


def load_env():
    p = os.path.join(REPO, ".env")
    if os.path.exists(p):
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


def save(path, items, n_total, t0):
    tmp = path + ".part"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"meta": {"system": "base_llm", "model": GEN_MODEL,
                            "question_file": "eval/question_bank/paper_eval_set.yaml",
                            "prompts": {"system": SYSTEM_PROMPT, "user_template": USER_TEMPLATE},
                            "params": {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS},
                            "note": "与档 0/1/2 口径对等（唯一差异=无检索）；"
                                    "prompt 只去掉【资料】块与"
                                    "“依据给定的资料”一句",
                            "n_done": len(items), "n_total": n_total,
                            "elapsed_sec": round(time.time() - t0, 1),
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                   "items": items}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    load_env()
    from src.utils import Config
    from openai import OpenAI
    cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or cfg.llm.api_key,
                    base_url=cfg.llm.base_url)

    data = yaml.safe_load(io.open(QUESTIONS, encoding="utf-8"))
    questions = data["items"] if isinstance(data, dict) else data
    if args.limit:
        questions = questions[:args.limit]

    done = {}
    if os.path.exists(args.out):
        try:
            prev = json.load(io.open(args.out, encoding="utf-8"))
            done = {r["id"]: r for r in (prev.get("items") or [])}
            print(f"[base_llm] 续跑：已有 {len(done)} 条", flush=True)
        except Exception as e:
            print(f"[base_llm] 旧结果读取失败（忽略）: {e}", flush=True)

    items = list(done.values())
    todo = [q for q in questions if q["id"] not in done]
    print(f"[base_llm] 待跑 {len(todo)}/{len(questions)}", flush=True)
    if not todo:
        return 0

    t0 = time.time()

    def work(q):
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=GEN_MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": USER_TEMPLATE.format(
                                  question=q["question"])}])
                ch = r.choices[0]
                u = r.usage
                return q, {"answer": ch.message.content or "",
                           "finish_reason": ch.finish_reason,
                           "tokens_used": {"prompt": getattr(u, "prompt_tokens", 0),
                                           "completion": getattr(u, "completion_tokens", 0)},
                           "error": None}
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:150]}"
                time.sleep(2 * (attempt + 1))
        return q, {"answer": "", "finish_reason": "error", "tokens_used": {}, "error": last}

    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for q, r in ex.map(work, todo):
            n += 1
            items.append({"id": q["id"], "question": q["question"], "cls": q.get("class"),
                          "answer": r["answer"], "tokens_used": r["tokens_used"],
                          "gen_finish_reason": r["finish_reason"], "error": r["error"],
                          "answer_chars": len(r["answer"])})
            if n % 10 == 0 or n == len(todo):
                save(args.out, items, len(questions), t0)
                print(f"[base_llm] {n}/{len(todo)} 已落盘（{len(items)} 条）", flush=True)
    print(f"[base_llm] 完成：{len(items)} 条 → {os.path.relpath(args.out, REPO)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
