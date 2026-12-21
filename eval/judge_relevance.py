"""LLM-based relevance judge scoring answers on a 1-5 scale."""

import argparse
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

env_file = os.path.join(REPO, ".env")
if os.path.exists(env_file):
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        for line in open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()

from openai import OpenAI
import httpx

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")

RUBRIC = """你是白酒工艺领域专家评审。请评估「答案」对「问题」的相关性与质量，打 1-5 分。

评分锚点：
5 = 准确回答问题核心，结构完整（结论先行+分点+引用/标注），无编造
4 = 核心正确，个别细节缺失或不完整
3 = 方向正确，但关键点缺失或表述含糊
2 = 部分相关，但有明显错误或答偏主题
1 = 答非所问 / 编造内容

硬性规则：
- 只评相关性，不评文采；答案长度不影响分数（短而准=5 分，长而空≤3 分）
- 答案编造具体数值（问题上下文之外的数据）→ 直接 ≤2
- 答案编造工艺原因/排查措施/处理流程等非数值内容（凭预训练知识的通用
  套话式展开，无任何具体依据感）→ 直接 ≤2
- 结构完整但内容为通用套话/万金油式展开（「加强管理、注意控制」类）→ 最高 3 分
- **瞎编的完整不是完整**：结构齐全但核心内容凭空编造（原因/措施/参数
  无依据）不得因结构完整给 4-5 分，按编造降档
- 诊断类问题（问原因/排查/处理）：按「现象确认 → 原因排序 → 排查步骤 →
  解决措施」的完整性评分

示例：
问题：什么是高级醇？
答案：高级醇是发酵中酵母代谢产生的杂醇，含量高会带来苦涩感。—— 5 分
问题：高级醇超标怎么处理？
答案：高级醇很重要，要多注意。—— 3 分（方向对但无具体措施）
问题：什么是高级醇？
答案：高级醇是红色的，适合冬天喝。—— 1 分（编造/答非所问）

输出格式：第一行「分数」（仅 1-5 数字），第二行「理由」（≤50 字）。"""


def judge_once(client, model, question, answer, temperature, retries=2):
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": RUBRIC},
                    {"role": "user", "content": f"问题：{question}\n答案：{answer}"},
                ],
                
                
                
                
                
                
                
                
                
                
                temperature=temperature, max_tokens=4000,
            )
            text = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            
            import time
            print(f"  API 异常（重试 {attempt+1}/{retries+1}）: {str(e)[:60]}",
                  flush=True)
            time.sleep(2)
            text = ""
        m = re.search(r"\b([1-5])\b", text)
        if m:
            return int(m.group(1)), text
    return None, text[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit", action="store_true", help="输出 40 题专家复核表")
    ap.add_argument("--limit", type=int, default=0, help="只判前 N 题（冒烟）")
    ap.add_argument("--eval-set", default=EVAL_SET,
                    help="评测集文件（默认 paper_eval_set.yaml；冒烟可用小样本）")
    args = ap.parse_args()

    config = yaml.safe_load(io.open(os.path.join(REPO, "config.yaml"), encoding="utf-8"))
    llm = config["llm"]
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or llm["api_key"],
                    base_url=llm["base_url"],
                    timeout=httpx.Timeout(60.0, connect=10.0), max_retries=1)

    
    data = yaml.safe_load(io.open(args.eval_set, encoding="utf-8")) or {}
    q_by_id = {q["id"]: q for q in data.get("items", [])}
    targets = [q for q in data.get("items", [])
               if q["class"] == "C"
               or (q["class"] == "A" and q.get("judge_mode") == "relevance")]
    if args.limit:
        targets = targets[:args.limit]
    print(f"judge 判分目标: {len(targets)} 题"
          f"（A-relevance {sum(1 for q in targets if q['class']=='A')}"
          f" + C {sum(1 for q in targets if q['class']=='C')})")

    answers = json.load(io.open(args.answers, encoding="utf-8"))
    ans_by_id = {it["id"]: it.get("answer", "") for it in answers.get("items", [])}

    items, flagged = [], []
    for i, q in enumerate(targets, 1):
        qid = q["id"]
        answer = ans_by_id.get(qid, "")
        print(f"[{i}/{len(targets)}] {qid} ...", flush=True)
        j1, r1 = judge_once(client, llm["model"], q["question"], answer, 0.3)
        j2, r2 = judge_once(client, llm["model"], q["question"], answer, 0.7)
        if j1 is None or j2 is None:
            
            
            
            print(f"  [X] judge 解析失败: {r1[:60]} / {r2[:60]}", flush=True)
        if j1 is None or j2 is None:
            items.append({"id": qid, "class": q["class"], "subtype": q.get("subtype"),
                          "question": q["question"], "answer": answer,
                          "j1_t03": None, "j2_t07": None, "avg": None,
                          "j1_reason": r1, "j2_reason": r2, "flagged": True})
            continue
        avg = round((j1 + j2) / 2, 1)
        flag = abs(j1 - j2) >= 2
        if flag:
            flagged.append(qid)
        items.append({"id": qid, "class": q["class"], "subtype": q.get("subtype"),
                      "question": q["question"], "answer": answer,
                      "j1_t03": j1, "j2_t07": j2, "avg": avg,
                      "j1_reason": r1, "j2_reason": r2, "flagged": flag})
        if i % 20 == 0:
            _save(args.out, items, len(targets), flagged)

    _save(args.out, items, len(targets), flagged)
    print(f"完成: {len(items)} 题，flagged {len(flagged)} → {args.out}")

    if args.audit:
        _write_audit(items, args.out)


def _save(path, items, total, flagged):
    avgs = [it["avg"] for it in items if it.get("avg") is not None]
    j1s = [it["j1_t03"] for it in items if it.get("j1_t03") is not None]
    j2s = [it["j2_t07"] for it in items if it.get("j2_t07") is not None]
    mean = round(sum(avgs) / len(avgs), 3) if avgs else None
    import statistics
    std = round(statistics.pstdev(avgs), 3) if avgs else None
    rho = _spearman(j1s, j2s)
    out = {"meta": {"judge_model": "deepseek-v4-flash", "temps": [0.3, 0.7],
                    "total": total, "done": len(items)},
           "summary": {"n": len(items), "mean": mean, "std": std,
                       "temp_spearman_rho": rho, "flagged": len(flagged)},
           "items": items}
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def _spearman(a, b):
    
    if len(a) < 3 or len(a) != len(b):
        return None
    def _rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        ranks = [0] * len(x)
        for r, i in enumerate(order):
            ranks[i] = r + 1
        return ranks
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return round(1 - 6 * d2 / (n * (n * n - 1)), 4)


def _write_audit(items, score_path):
    
    
    import random
    rng = random.Random(42)
    a_items = [it for it in items if it["class"] == "A"]
    c_items = [it for it in items if it["class"] == "C"]
    pick = rng.sample(a_items, min(20, len(a_items))) + \
           rng.sample(c_items, min(20, len(c_items)))
    lines = ["# judge 相关性专家复核表（κ 门禁：≥0.7）", "",
             "| # | id | 类 | 问题 | judge 平均分 | 专家打分 | 备注 |",
             "|---|----|----|------|------------|---------|------|"]
    for i, it in enumerate(pick, 1):
        lines.append(f"| {i} | {it['id']} | {it['class']} | {it['question'][:30]} | "
                     f"{it['avg']} |  |  |")
    audit_path = score_path.replace(".json", "_audit.md")
    with io.open(audit_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"专家复核表: {audit_path}（{len(pick)} 题）")


if __name__ == "__main__":
    main()
