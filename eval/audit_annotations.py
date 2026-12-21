"""B4 statement annotation consistency audit."""
import argparse
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

AUDIT_PROMPT = """你是白酒知识库 QA 系统的审计员。系统答案中每一句标注了其内容性质：
- [引用]：内容来自检索上下文/知识库（可溯源）
- [推演]：内容是基于已知信息的推理展开（无直接来源，但有逻辑链条）
- [推测]：内容是猜测性/经验性陈述（无依据）

请判断标注与实际内容是否一致：
- 内容看起来来自资料（有具体数值/标准/出处感）但标注为 [推演]/[推测] → 不一致
- 内容是推理/猜测但标注为 [引用] → 不一致
- 标注与内容性质相符 → 一致

标注句：
{statement}

只输出一行：一致 或 不一致"""


def _extract_annotated_statements(answer):
    
    sents = []
    for m in re.finditer(r"([^。；\n]*?)\s*\[(引用|推演|推测)\]", answer or ""):
        stmt = m.group(1).strip()
        if len(stmt) >= 6:
            sents.append({"statement": stmt, "label": m.group(2)})
    return sents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="抽检答案数（每题取首个标注句）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env_file = os.path.join(REPO, ".env")
    if os.path.exists(env_file):
        for line in io.open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())
    config = yaml.safe_load(io.open(os.path.join(REPO, "config.yaml"), encoding="utf-8"))
    llm = config["llm"]
    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or llm["api_key"],
                    base_url=llm["base_url"],
                    timeout=httpx.Timeout(60.0, connect=10.0), max_retries=2)

    
    answers = json.load(io.open("eval/results/paper_ours_v7.json", encoding="utf-8"))
    ev = yaml.safe_load(io.open("eval/question_bank/paper_eval_set.yaml", encoding="utf-8"))
    q_by_id = {q["id"]: q for q in ev["items"]}

    pool = []
    for it in answers["items"]:
        q = q_by_id.get(it["id"])
        if not q:
            continue
        if q["class"] not in ("A", "C"):
            continue
        sents = _extract_annotated_statements(it.get("answer", ""))
        if sents:
            pool.append((it["id"], q["class"], sents))
    random.seed(args.seed)
    random.shuffle(pool)
    
    
    n_a = args.n // 2
    n_c = args.n - n_a
    a_pool = [p for p in pool if p[1] == "A"]
    c_pool = [p for p in pool if p[1] == "C"]
    sample = a_pool[:n_a] + c_pool[:n_c]
    if len(sample) < args.n:
        sample = pool[: args.n]  
    print(f"抽检 {len(sample)} 题（池 {len(pool)} 题带标注，A {len(a_pool)} / C {len(c_pool)}）")

    results = []
    consist = 0
    for qid, cls, sents in sample:
        s = sents[0]  
        text = ""
        for _attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=llm["model"],
                    messages=[{"role": "system", "content": AUDIT_PROMPT},
                              {"role": "user", "content":
                               f"标注句：\n[{s['label']}] {s['statement']}"}],
                    temperature=0.0, max_tokens=800,
                )
                text = (resp.choices[0].message.content or "").strip()
                break
            except Exception:
                continue
        ok = "一致" in text and "不一致" not in text
        if "一致" in text and "不一致" in text:
            ok = text.rfind("一致") > text.rfind("不一致")
        consist += int(ok)
        results.append({"id": qid, "class": cls, "label": s["label"],
                        "statement": s["statement"], "verdict": "一致" if ok else "不一致"})
        if not ok:
            print(f"  ✗ {qid} [{s['label']}] {s['statement'][:50]}")

    out = {
        "n": len(sample),
        "consistency_rate": round(consist / len(sample), 4) if sample else None,
        "by_label": {},
        "items": results,
    }
    by_label = {}
    for r in results:
        b = by_label.setdefault(r["label"], {"n": 0, "ok": 0})
        b["n"] += 1
        b["ok"] += int(r["verdict"] == "一致")
    out["by_label"] = {k: round(v["ok"] / v["n"], 3) for k, v in by_label.items()}
    with io.open("eval/results/annotation_consistency.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"一致性: {consist}/{len(sample)} = {consist/len(sample):.1%}")
    print(f"按标注: {out['by_label']}")
    print("→ eval/results/annotation_consistency.json")


if __name__ == "__main__":
    main()
