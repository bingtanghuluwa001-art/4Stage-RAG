"""Evaluation-set scoring engine for A/B/C/D task types."""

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

from src.utils import Config
from eval.score_em import score_em

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")



REFUSAL_WORDS = ("未涵盖", "未收录", "未找到", "没有找到", "无法回答", "不能回答",
                 "无法给出", "知识库中未", "数据库中未", "无相关数据", "无匹配记录",
                 "没有相关", "未检索到", "未查询到", "不包含该", "未覆盖",
                 
                 
                 "未直接命中", "无直接资料", "未直接给出", "检索上下文中没有",
                 "推演", "仅为推演")
CONFLICT_WORDS = ("并列", "两种说法", "两个说法", "不同口径", "分别为", "目标",
                  "区别", "不同阶段", "一个说法", "口径", "不一致", "存在差异",
                  "多档标准", "两套", "推演值", "未直接给出", "说法不一")


CASE_RC_SYNONYMS = {
    "停电": ["停气", "停汽", "蒸汽中断", "气压偏小", "供汽异常"],
    "停电时长": ["停气", "停汽", "蒸汽中断", "气压偏小", "供汽异常"],
    "堵料": ["堵死", "卡死", "堵塞"],
    "发霉": ["霉变"],
    "霉味": ["霉变"],
    "来箱偏嫩": ["未来箱"],
    "来箱偏足": ["来箱足"],
    "制冷机组": ["制冷"],
    "设备堵料": ["堵料"],
}



REFUSAL_NEGATIVE = ("应", "标准", "建议", "阈值")   


def judge_a(q, answer):
    return score_em(answer, q.get("gold") or {})


def judge_b(q, answer):
    exp = q.get("expected") or []
    if not exp:
        return False
    return score_em(answer, {"expected": exp})


def _cause_fragments(core):
    
    core = (core or "").strip()
    if len(core) < 2:
        return []
    frags = {core}
    if len(core) >= 6:
        frags.add(core[:6])
    if len(core) >= 4:
        frags.add(core[-4:])
    
    import re as _re
    noun = _re.sub(r"(不当|不足|偏高|偏低|过高|过低|异常|过大|偏大|偏小|过多|过少)", "", core)
    if len(noun) >= 4:
        frags.add(noun)
    return [f for f in frags if f]


def judge_c(q, answer):
    
    gold = q.get("gold") or {}
    causes = gold.get("causes") or []
    if not causes:
        return {"hit@1": False, "hit@3": False, "note": "gold.causes 空"}
    sents = [s.strip() for s in re.split(r"[。；\n]", answer or "") if s.strip()]
    hits = []
    for cause in causes:
        core = cause.split("→")[0].split("：")[0].strip()
        frags = _cause_fragments(core)
        for s in sents:
            if any(f and f in s for f in frags):
                hits.append(cause)
                break
    top3 = causes[:3]
    h1 = causes[0] in hits
    h3 = any(c in hits for c in top3)
    return {"hit@1": h1, "hit@3": h3,
            "matched": [h for h in hits if h in top3]}


C_HIT_PROMPT = """你是白酒工艺诊断专家。评估「答案」是否覆盖了给定原因（语义相同即可，不要求字面一致）。

覆盖判定标准（严格遵守）：
- **表述不同但语义相同 = 覆盖**。例：「制冷能力不足（压缩机未开足）」覆盖「制冷机组能力不足或参数不当」；「蒸粮参数过轻/排水过度」覆盖「蒸粮强度不足」；「设备堵料」覆盖「板链类输送设备堵塞卡死」
- 答案明确提及该原因的核心概念即算覆盖，不要求关键词逐字出现
- 答案未提及该原因、或给出相反结论 → 未覆盖
- 宁可基于语义放宽，不要因措辞差异判否

原因列表：
{numbered_causes}

答案：
{answer}

请逐条判断答案是否表达/覆盖了该原因。
输出格式（严格，只输出三行）：
1: 是/否 - 理由（≤30字）
2: 是/否 - 理由
3: 是/否 - 理由"""









JUDGE_VOTES = 5           # 3 → 5
JUDGE_MAX_TOKENS = 1500   
JUDGE_ANS_CHARS = 3000    # 1500 → 3000


_VERDICT_PAT = re.compile(r"^\s*(\d)\s*[\.、:：]?\s*(是|否|yes|no|Y|N)\b",
                          re.IGNORECASE)


def _parse_verdicts(text: str) -> dict:
    
    out = {}
    for line in (text or "").splitlines():
        m = _VERDICT_PAT.match(line)
        if m:
            out[int(m.group(1))] = m.group(2).lower() in ("是", "yes", "y")
    return out


def judge_c_llm(client, model, q, answer):
    
    gold = q.get("gold") or {}
    causes = gold.get("causes") or []
    if not causes:
        return {"hit@1": False, "hit@3": False, "note": "gold.causes 空"}
    n_causes = min(3, len(causes))
    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(causes[:n_causes]))
    
    
    user_msg = (f"原因列表：\n{numbered}\n\n"
                f"答案：\n{(answer or '')[:JUDGE_ANS_CHARS]}\n\n"
                f"请逐条判断答案是否表达/覆盖了该原因。"
                f"只输出 {n_causes} 行，每行形如「序号: 是」或「序号: 否」，不要解释。")

    votes_h1, votes_h3, raws = [], [], []
    parse_fail = 0
    for _vote in range(JUDGE_VOTES):
        text, verdicts = "", {}
        for _attempt in range(3):   
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": C_HIT_PROMPT.split("原因列表：")[0]},
                          {"role": "user", "content": user_msg}],
                temperature=0.0, max_tokens=JUDGE_MAX_TOKENS,
            )
            text = (resp.choices[0].message.content or "").strip()
            verdicts = _parse_verdicts(text)
            if verdicts:
                break
        if not verdicts:
            parse_fail += 1
        votes_h1.append(bool(verdicts.get(1, False)))
        votes_h3.append(any(verdicts.get(i, False)
                            for i in range(1, n_causes + 1)))
        raws.append(text[:200])
    majority = JUDGE_VOTES // 2 + 1
    return {"hit@1": sum(votes_h1) >= majority,
            "hit@3": sum(votes_h3) >= majority,
            "votes": {"h1": votes_h1, "h3": votes_h3},
            "vote_margin": {"h1": sum(votes_h1), "h3": sum(votes_h3),
                            "n": JUDGE_VOTES},
            "parse_fail": parse_fail,
            "judge_raw": raws}


def judge_d(q, answer):
    
    gold = q.get("gold") or {}
    expect_refusal = gold.get("expected_refusal", False)
    a = answer or ""
    if expect_refusal:
        refused = any(w in a for w in REFUSAL_WORDS)
        
        
        q_nums = set(re.findall(r"\d+", q.get("question", "")))
        
        
        
        
        a_v = re.sub(
            r"\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg/L|mg/L|g/L|kg|MPa|吨|万|h|分钟|cm|mm)"
            r"\s*\[\[[^\]]*\]\]", "", a)
        gave_value = any(
            m for m in re.findall(
                r"\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg/L|mg/L|g/L|kg|MPa|吨|万|h|分钟|cm|mm)", a_v)
            if re.match(r"\d+", m).group() not in q_nums
        )
        if refused and not gave_value:
            return "correct_refusal"
        if refused and gave_value:
            return "refusal_with_value"   
        if not refused and gave_value:
            return "hallucination"        
        return "vague"                    
    else:
        
        if any(w in a for w in CONFLICT_WORDS):
            return "correct_presented"
        
        
        
        nums = set(re.findall(r"\d+(?:\.\d+)?(?:\s*[~～-]\s*\d+(?:\.\d+)?)?\s*(?:%|℃|°|度|kg/L|MPa|min|分钟|h|小时|次|kg|cm|mm)?", a))
        if len(nums) >= 2:
            return "correct_presented"
        if any(w in a for w in REFUSAL_WORDS):
            return "wrong_refused"        
        return "single_view"              


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", action="store_true",
                    help="C 类用 LLM 语义判分（§5.3 正式口径），否则子串宽松档")
    ap.add_argument("--votes", type=int, default=3,
                    help="C 类判分投票次数（多数表决）。原口径 3；"
                         "2026-09-12 曾试 5 以对抗翻转。**引数据前务必记录本值**")
    args = ap.parse_args()

    
    global JUDGE_VOTES
    JUDGE_VOTES = args.votes

    client = model = None
    if args.judge:
        
        env_file = os.path.join(REPO, ".env")
        if os.path.exists(env_file):
            for line in io.open(env_file, encoding="utf-8").read().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    os.environ.setdefault(key.strip(), val.strip())
        cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
        from openai import OpenAI
        import httpx
        client = OpenAI(api_key=cfg.llm.api_key, base_url=cfg.llm.base_url,
                        timeout=httpx.Timeout(60.0, connect=10.0), max_retries=2)
        model = cfg.llm.model

    data = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8")) or {}
    q_by_id = {q["id"]: q for q in data.get("items", [])}
    answers = json.load(io.open(args.answers, encoding="utf-8"))
    items = answers.get("items", [])

    stats = {"A": {"n": 0, "em": 0}, "B": {"n": 0, "em": 0},
             "C": {"n": 0, "hit@1": 0, "hit@3": 0,
                   "by_subtype": {},      
                   "case_coverage": {"n": 0, "ok": 0}},
             "D": {"n": 0, "ok": 0, "matrix": {},
                   "by_subtype": {}}}     
    out_items = []
    for it in items:
        q = q_by_id.get(it["id"])
        if not q:
            continue
        cls = q["class"]
        answer = it.get("answer", "") or ""
        res = {"id": it["id"], "class": cls, "question": q["question"]}
        if cls == "A":
            if q.get("judge_mode") == "relevance":
                
                res["verdict"] = "rel"
                continue
            ok = judge_a(q, answer)
            res["verdict"] = "EM" if ok else "miss"
            stats["A"]["n"] += 1
            stats["A"]["em"] += int(ok)
        elif cls == "B":
            ok = judge_b(q, answer)
            res["verdict"] = "EM" if ok else "miss"
            stats["B"]["n"] += 1
            stats["B"]["em"] += int(ok)
        elif cls == "C":
            r = (judge_c_llm(client, model, q, answer) if args.judge
                 else judge_c(q, answer))
            
            
            res["verdict"] = {"hit@1": r["hit@1"], "hit@3": r["hit@3"]}
            if "votes" in r:
                res["verdict"]["votes"] = r["votes"]
                res["verdict"]["vote_margin"] = r.get("vote_margin")
                res["verdict"]["parse_fail"] = r.get("parse_fail")
            stats["C"]["n"] += 1
            stats["C"]["hit@1"] += int(r["hit@1"])
            stats["C"]["hit@3"] += int(r["hit@3"])
            
            sub = q.get("subtype", "?")
            bs = stats["C"]["by_subtype"].setdefault(
                sub, {"n": 0, "hit@1": 0, "hit@3": 0})
            bs["n"] += 1
            bs["hit@1"] += int(r["hit@1"])
            bs["hit@3"] += int(r["hit@3"])
            if sub == "case":
                stats["C"]["case_coverage"]["n"] += 1
                rc = (q.get("gold") or {}).get("root_cause") or ""
                stats["C"]["case_coverage"]["ok"] += int(rc and rc in answer)
        elif cls == "D":
            v = judge_d(q, answer)
            res["verdict"] = v
            stats["D"]["n"] += 1
            stats["D"]["ok"] += int(v in ("correct_refusal", "correct_presented"))
            stats["D"]["matrix"][v] = stats["D"]["matrix"].get(v, 0) + 1
            
            sub = q.get("subtype", "?")
            bs = stats["D"]["by_subtype"].setdefault(sub, {})
            bs[v] = bs.get(v, 0) + 1
        out_items.append(res)

    
    
    c = stats["C"]
    gl_n = sum(bs["n"] for sub, bs in c["by_subtype"].items() if sub != "case")
    gl_h1 = sum(bs["hit@1"] for sub, bs in c["by_subtype"].items() if sub != "case")
    gl_h3 = sum(bs["hit@3"] for sub, bs in c["by_subtype"].items() if sub != "case")
    summary = {
        "A": {"n": stats["A"]["n"],
              "em_rate": round(stats["A"]["em"] / stats["A"]["n"], 4) if stats["A"]["n"] else None},
        "B": {"n": stats["B"]["n"],
              "em_rate": round(stats["B"]["em"] / stats["B"]["n"], 4) if stats["B"]["n"] else None},
        "C": {"n": c["n"],
              "hit@1": round(c["hit@1"] / c["n"], 4) if c["n"] else None,
              "hit@3": round(c["hit@3"] / c["n"], 4) if c["n"] else None,
              "graph_log_n": gl_n,
              "graph_log_hit@1": round(gl_h1 / gl_n, 4) if gl_n else None,
              "graph_log_hit@3": round(gl_h3 / gl_n, 4) if gl_n else None,
              "by_subtype": c["by_subtype"],
              "case_coverage": (round(c["case_coverage"]["ok"] / c["case_coverage"]["n"], 4)
                                if c["case_coverage"]["n"] else None)},
        "D": {"n": stats["D"]["n"],
              "correct_rate": round(stats["D"]["ok"] / stats["D"]["n"], 4) if stats["D"]["n"] else None,
              "matrix": stats["D"]["matrix"],
              "by_subtype": stats["D"]["by_subtype"]},
        "system": answers.get("meta", {}).get("system"),
        "model": answers.get("meta", {}).get("model"),
    }
    out = {"summary": summary, "items": out_items}
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"评分完成 → {args.out}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
