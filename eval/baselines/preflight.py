"""Pre-run checks for data, indexes, interpreters, and dependencies."""

import hashlib
import io
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = os.path.join(REPO, "eval", "results")
BASEINDEX = "./baseindex"
FREEZE = os.path.join(RESULTS, "_judge_freeze_hashes_20260914.json")
EVAL_SET = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")

TIERS = [("0 BM25", "bm25", "python"),
         ("1 LlamaIndex", "llamaindex", "python"),
         ("2 Haystack", "haystack", "python"),
         ("5 LightRAG", "lightrag", "python")]

OK, WARN, BAD = "[OK]  ", "[WARN]", "[BAD] "
problems = []


def env_load():
    env = {}
    p = os.path.join(REPO, ".env")
    if os.path.exists(p):
        for line in io.open(p, encoding="utf-8").read().splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
    return env


def sha(path):
    return hashlib.sha256(io.open(path, "rb").read()).hexdigest()


def check_frozen():
    print("== A 冻结项（判分器 + 题集）==")
    if not os.path.exists(FREEZE):
        print(f"{BAD}冻结核对表缺失：{FREEZE}")
        problems.append("冻结核对表缺失")
        return
    frozen = json.load(io.open(FREEZE, encoding="utf-8"))
    for rel, meta in frozen.items():
        p = os.path.join(REPO, rel.replace("/", os.sep))
        if not os.path.exists(p):
            print(f"{BAD}{rel} 不存在")
            problems.append(f"{rel} 不存在")
            continue
        h = sha(p)
        if h == meta["sha256"]:
            print(f"{OK}{rel}")
        else:
            print(f"{BAD}{rel} 哈希不符！冻结 {meta['sha256'][:16]}… 实际 {h[:16]}…")
            problems.append(f"{rel} 哈希不符")


def check_env():
    print("\n== B 环境 ==")
    import yaml
    cfg = yaml.safe_load(io.open(os.path.join(REPO, "config.yaml"), encoding="utf-8"))
    cache = cfg["embedding"].get("cache_enabled")
    if cache is False:
        print(f"{OK}cache_enabled = false（并行跑批必须如此）")
    else:
        print(f"{BAD}cache_enabled = {cache} —— 并行跑批会争用 embedding_cache.pkl")
        problems.append("cache_enabled 未关闭")

    for sub, must in [("bm25", "bm25.pkl"), ("llamaindex", "index.faiss"),
                      ("haystack", "chroma"), ("lightrag", "kv_store_doc_status.json")]:
        p = os.path.join(BASEINDEX, sub, must)
        print(f"{OK if os.path.exists(p) else BAD}库 {sub}/{must}"
              + ("" if os.path.exists(p) else " 缺失"))
        if not os.path.exists(p):
            problems.append(f"库 {sub} 缺失")

    ds = os.path.join(BASEINDEX, "lightrag", "kv_store_doc_status.json")
    if os.path.exists(ds):
        d = json.load(io.open(ds, encoding="utf-8"))
        n = sum(1 for v in d.values() if v.get("status") == "processed")
        print(f"{OK if n > 0 else BAD}LightRAG 索引 {n} processed")
        if n == 0:
            problems.append("LightRAG 索引没有已处理文档")

    for label, tier, py in TIERS:
        exists = (py == "python") or os.path.exists(py)
        print(f"{OK if exists else BAD}{label} 解释器 {py}")
        if not exists:
            problems.append(f"{label} 解释器缺失")


def check_progress():
    import yaml
    print("\n== C 进度 ==")
    qitems = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))["items"]
    q = [x["id"] for x in qitems]
    pos_of = {x["id"]: k + 1 for k, x in enumerate(qitems)}
    todo = []
    for label, tier, _py in TIERS:
        p = os.path.join(RESULTS, f"main_{tier}.json")
        if not os.path.exists(p):
            print(f"{WARN}{label}: 无产物")
            todo.append((label, tier, 933, [], [], False))
            continue
        d = json.load(io.open(p, encoding="utf-8"))
        items = d["items"]
        ids = {i["id"] for i in items}
        bad = [i["id"] for i in items
               if not (i.get("answer") or "").strip() or i.get("error")]
        miss = [x for x in q if x not in ids]
        valid = len(items) - len(bad)
        done = not miss and not bad
        tag = OK if done else WARN
        print(f"{tag}{label}: 记录 {len(ids):3d} · 有效 {valid:3d} · 行内失效 {len(bad)} "
              f"· 缺失 {len(miss)}")
        if bad:
            print(f"      行内失效：{', '.join(bad[:12])}")
        if miss:
            print(f"      缺失（前 12）：{', '.join(miss[:12])}")
        
        
        
        
        if not done:
            pend = sorted(pos_of[x] for x in set(miss) | set(bad) if x in pos_of)
            last = pend[-1] if pend else 0
            can = (last % 5 == 0) or (last == len(q))
            print(f"      落盘可达性：{'✅ 会落盘' if can else '❌ 不会落盘'}"
                  f"（末尾待跑位置 {last}，{last}%5={last % 5}）"
                  + ("" if can else " → **必须先删末尾 5 条记录**，否则跑完不落盘"))
            if not can:
                problems.append(f"{label} 续跑不落盘，需先删末尾 5 条")
        if not done:
            todo.append((label, tier, len(miss), miss, bad, can))
    return todo


def check_quota(env):
    print("\n== D 额度与连通性 ==")
    key = env.get("DEEPSEEK_API_KEY", "")
    try:
        req = urllib.request.Request(
            "https://api.deepseek.com/user/balance",
            headers={"Authorization": "Bearer " + key, "Accept": "application/json"})
        b = json.load(urllib.request.urlopen(req, timeout=20))["balance_infos"][0]
        bal = float(b["total_balance"])
        print(f"{OK if bal > 20 else WARN}DeepSeek 余额 {bal:.2f} CNY")
        if bal <= 20:
            problems.append(f"余额偏低 {bal:.2f}")
    except Exception as e:
        print(f"{BAD}余额查询失败：{type(e).__name__} {e}")
        problems.append("余额查询失败")

    dk = env.get("DASHSCOPE_API_KEY", "")
    t0 = time.time()
    try:
        body = json.dumps({"model": "text-embedding-v3", "input": ["连通性测试"],
                           "dimensions": 1024}).encode()
        req = urllib.request.Request(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings",
            headers={"Authorization": "Bearer " + dk,
                     "Content-Type": "application/json"}, data=body)
        urllib.request.urlopen(req, timeout=25)
        print(f"{OK}DashScope embedding 可达（{time.time()-t0:.2f}s）")
    except Exception as e:
        print(f"{BAD}DashScope embedding 不可达：{type(e).__name__} {e}")
        problems.append("DashScope 不可达")


def main():
    print("=" * 62)
    print("跑批预检 —— 主表四档（2026-09-15）")
    print("=" * 62)
    check_frozen()
    check_env()
    todo = check_progress()
    check_quota(env_load())

    print("\n== E 结论 ==")
    if problems:
        print(f"{BAD}有 {len(problems)} 项必须先处理：")
        for x in problems:
            print(f"      · {x}")
    else:
        print(f"{OK}环境检查全过。")
    if not todo:
        print(f"{OK}四档均已完整（933 且无失效）→ 可直接进入判分（方案 §四）")
    else:
        print("待跑：")
        for label, tier, nmiss, miss, bad, can in todo:
            print(f"      · {label}：缺 {nmiss} + 行内失效 {len(bad)}"
                  + ("" if can else "  ⟵ 需先删末尾 5 条记录才能落盘"))
        print("\n续跑命令（逐条执行，可从断点继续）：")
        for label, tier, _py in TIERS:
            py = dict((t, p) for _, t, p in TIERS)[tier]
            print(f"  {py} eval/baselines/run_tier.py --tier {tier} \\")
            print(f"    --out eval/results/main_{tier}.json "
                  f"--dump eval/results/main_{tier}_dump.jsonl")
        print("\n⚠️ 跑完必须核对「记录数 = 933」——run_tier 续跑几乎不落盘；")
        print("   若不足：删掉末尾 5 条记录再续跑（位置 930/933 变待跑，落盘才触发）")
        print("   详见 内部设计文档 §六 的 bug 小节")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
