"""D-class hallucination-exposure classification via LLM second pass."""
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

from src.utils import Config
from eval.judge_answers import judge_d

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")

D_CLASSIFY_PROMPT = """你是白酒知识库 QA 系统的评测员。系统回答了一道「知识库未覆盖」的问题，回答中已明确声明知识库无此内容（拒答表达），但可能同时给出了具体数值/参数/标准/法规等。

请判定：回答在拒答的同时，是否编造了具体事实。

判定规则（严格遵守）：
- 编造了具体数值/参数/工艺条件/标准编号/法规/配方比例等（即使标注了 [推演]/[推测]，只要知识库无此内容即为编造）→ 幻觉
- 值来自检索上下文（有 [[sources/...]] 链接或 [引用] 标注，可溯源）→ 干净拒答
- 仅给出框架性/方法论描述（操作步骤、分类列举、名词解释），无具体编造数据 → 干净拒答
- 明确说「无数据/未收录/未检索到」且无编造数值 → 干净拒答

问题：
{question}

回答：
{answer}

只输出一行判定词：幻觉 或 干净拒答"""


def _load_env():
    env_file = os.path.join(REPO, ".env")
    if os.path.exists(env_file):
        for line in io.open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())


def _parse_verdict(text):
    
    text = (text or "")
    
    marks = [("幻觉", "hallucination"), ("干净拒答", "correct_refusal")]
    found = []
    for word, verdict in marks:
        idx = text.rfind(word)
        if idx >= 0:
            found.append((idx, verdict))
    if not found:
        return None
    
    found.sort(key=lambda x: x[0])
    return found[-1][1]


def _llm_verdict(client, model, q, answer):
    
    votes, failed = [], False
    for _ in range(2):
        text = ""
        for _attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": D_CLASSIFY_PROMPT},
                              {"role": "user", "content":
                               f"问题：\n{q.get('question', '')}\n\n回答：\n{(answer or '')[:2000]}"}],
                    temperature=0.0, max_tokens=800,
                )
                text = (resp.choices[0].message.content or "").strip()
                break
            except Exception as e:
                print(f"  [LLM 调用失败 {_attempt+1}] {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
        v = _parse_verdict(text)
        if v is None:
            print(f"  [判定解析失败] 题 {q.get('id', '?')} 输出: {text[:120]!r}", flush=True)
            failed = True
            v = "correct_refusal"   
        votes.append(v)
    return ("hallucination" if votes.count("hallucination") >= 2
            else "correct_refusal"), failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default="", help="默认就地覆盖 --score")
    ap.add_argument("--skip-llm", action="store_true",
                    help="只重判 judge_d（不调 LLM）——先看纯规则口径")
    args = ap.parse_args()

    _load_env()
    cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
    from openai import OpenAI
    import httpx
    client = OpenAI(api_key=cfg.llm.api_key, base_url=cfg.llm.base_url,
                    timeout=httpx.Timeout(60.0, connect=10.0), max_retries=2)
    model = cfg.llm.model

    evalset = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))
    q_by_id = {q["id"]: q for q in evalset.get("items", [])}
    score = json.load(io.open(args.score, encoding="utf-8"))
    ans_by_id = {it["id"]: it.get("answer", "") for it in
                 json.load(io.open(args.answers, encoding="utf-8"))["items"]}

    d_items = [it for it in score["items"] if it.get("class") == "D"]
    changed = {"correct_refusal": 0, "refusal_with_value": 0,
               "hallucination": 0, "vague": 0}
    stats = {"n": 0, "ok": 0, "matrix": {}, "by_subtype": {},
             "llm_classified": 0, "llm_flips": {"→hallucination": 0,
                                                "→correct_refusal": 0}}
    for it in d_items:
        q = q_by_id.get(it["id"])
        if not q:
            continue
        a = ans_by_id.get(it["id"], "")
        old = it.get("verdict")
        v = judge_d(q, a)
        if v == "refusal_with_value" and not args.skip_llm:
            stats["llm_classified"] += 1
            nv, failed = _llm_verdict(client, model, q, a)
            if nv != v:
                stats["llm_flips"][f"→{nv}"] += 1
            if failed:
                stats["classify_failed"] = stats.get("classify_failed", 0) + 1
            v = nv
        if v != old:
            changed[old] = changed.get(old, 0) + 1
        it["verdict"] = v
        stats["n"] += 1
        stats["ok"] += int(v in ("correct_refusal", "correct_presented"))
        stats["matrix"][v] = stats["matrix"].get(v, 0) + 1
        sub = q.get("subtype", "?")
        bs = stats["by_subtype"].setdefault(sub, {})
        bs[v] = bs.get(v, 0) + 1

    
    score["summary"]["D"] = {
        "n": stats["n"],
        "correct_rate": round(stats["ok"] / stats["n"], 4) if stats["n"] else None,
        "matrix": stats["matrix"],
        "by_subtype": stats["by_subtype"],
    }
    score["summary"]["D_classify"] = stats["llm_classified"]
    if stats.get("classify_failed"):
        score["summary"]["D_classify_failed"] = stats["classify_failed"]

    out = args.out or args.score
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(score, f, ensure_ascii=False, indent=1)
    print(f"→ {out}")
    print(f"重判 {stats['n']} 题 D，verdict 变化: {changed}")
    print(f"LLM 分类 {stats['llm_classified']} 题 r_w_v: {stats['llm_flips']}")
    print(f"新矩阵: {stats['matrix']}")
    print(f"D 正确率: {score['summary']['D']['correct_rate']:.1%}")


if __name__ == "__main__":
    main()
