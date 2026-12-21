"""Tier 3: build the Graph (LightRAG) index."""

import argparse
import asyncio
import io
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

CORPUS = os.path.join(HERE, "_corpus", "corpus_v1.jsonl")
DEFAULT_WORK_DIR = "./baseindex/lightrag"
CONFIG_PATH = os.path.join(REPO, "config.yaml")


def load_env() -> dict:
    env = {}
    p = os.path.join(REPO, ".env")
    if os.path.exists(p):
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
                os.environ.setdefault(k.strip(), v.strip())
    return env


def deepseek_balance(api_key: str) -> float | None:
    
    try:
        req = urllib.request.Request(
            "https://api.deepseek.com/user/balance",
            headers={"Authorization": "Bearer " + api_key})
        r = json.load(urllib.request.urlopen(req, timeout=20))
        for b in r.get("balance_infos", []):
            if b.get("currency") == "CNY":
                return float(b.get("total_balance", 0))
    except Exception as e:
        print(f"[lightrag] 余额查询失败: {type(e).__name__} {str(e)[:120]}", flush=True)
    return None


def doc_status_stats(work_dir: str) -> dict:
    p = os.path.join(work_dir, "kv_store_doc_status.json")
    if not os.path.exists(p):
        return {}
    with io.open(p, encoding="utf-8") as f:
        s = json.load(f)
    stats = {}
    for v in s.values():
        k = v.get("status", "unknown")
        stats[k] = stats.get(k, 0) + 1
    stats["_total"] = len(s)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=0, help="只跑前 N 页（0=全量）")
    ap.add_argument("--balance-floor", type=float, default=0.0,
                    help="余额低于此值即停（CNY）")
    ap.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    ap.add_argument("--balance-check-every", type=int, default=5, help="每 N 页查一次余额")
    ap.add_argument("--only", default="", help="只插这一页（page_id），用于单页补救")
    args = ap.parse_args()

    env = load_env()
    ds_key = env.get("DEEPSEEK_API_KEY") or ""
    if not ds_key:
        print("[lightrag] !! 缺 DEEPSEEK_API_KEY")
        return 1

    from lightrag import LightRAG
    from lightrag.llm.openai import openai_complete_if_cache
    from lightrag.utils import EmbeddingFunc
    from src.embedder import DashScopeEmbedder
    from src.utils import Config

    config = Config.from_yaml(CONFIG_PATH)

    pages = []
    with io.open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pages.append(json.loads(line))
    if args.only:
        pages = [p for p in pages if p["page_id"] == args.only]
        if not pages:
            print(f"[lightrag] !! 语料里没有 {args.only}")
            return 1
    elif args.max_docs:
        pages = pages[:args.max_docs]
    print(f"[lightrag] 语料 {len(pages)} 页，落点 {args.work_dir}", flush=True)

    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "",
    )

    async def embedding_func(texts):
        import numpy as np
        return np.vstack([embedder.encode(t) for t in texts])

    async def llm_func(prompt, system_prompt=None, **kwargs):
        
        
        return await openai_complete_if_cache(
            model="deepseek-v4-flash",
            prompt=prompt,
            system_prompt=system_prompt,
            base_url=config.llm.base_url,
            api_key=ds_key,
            **kwargs,
        )

    embedding_func_obj = EmbeddingFunc(
        embedding_dim=config.embedding.dimension,
        max_token_size=8192,
        func=embedding_func,
        model_name=config.embedding.model,
    )

    os.makedirs(args.work_dir, exist_ok=True)
    rag = LightRAG(
        working_dir=args.work_dir,
        llm_model_func=llm_func,
        embedding_func=embedding_func_obj,
        embedding_batch_num=8,
    )
    asyncio.run(rag.initialize_storages())

    bal0 = deepseek_balance(ds_key)
    print(f"[lightrag] 起始余额: {bal0 if bal0 is not None else '未知'}", flush=True)

    t0 = time.time()
    done, skipped, failures = 0, 0, []
    stop_reason = "完成"
    for i, p in enumerate(pages, 1):
        pid, text = p["page_id"], p["text"]
        try:
            rag.insert(text, ids=pid, file_paths=f"10.wiki/{pid}.md")
            done += 1
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:200]}"
            
            
            if "already exists" in msg:
                skipped += 1
            else:
                failures.append({"page_id": pid, "error": msg})
        if i % 5 == 0 or i == len(pages):
            print(f"[lightrag] {i}/{len(pages)} 插入完成（新处理 {done}，跳过 {skipped}，"
                  f"异常 {len(failures)}），耗时 {time.time()-t0:.0f}s", flush=True)
        if args.balance_floor > 0 and i % args.balance_check_every == 0:
            bal = deepseek_balance(ds_key)
            if bal is not None:
                print(f"[lightrag]   余额 {bal:.2f}", flush=True)
                if bal < args.balance_floor:
                    stop_reason = f"余额 {bal:.2f} < 下限 {args.balance_floor:.2f}，提前停止"
                    print(f"[lightrag] {stop_reason}", flush=True)
                    break

    bal1 = deepseek_balance(ds_key)
    spent = (bal0 - bal1) if (bal0 is not None and bal1 is not None) else None
    stats = doc_status_stats(args.work_dir)

    print(f"\n[lightrag] ===== 本轮结束：{stop_reason} =====")
    print(f"[lightrag] 新处理 {done} 页，跳过（已 processed）{skipped} 页，"
          f"异常 {len(failures)} 页，耗时 {time.time()-t0:.0f}s")
    print(f"[lightrag] 余额 {bal0} → {bal1}，本轮 DeepSeek 花费 "
          f"{f'¥{spent:.2f}' if spent is not None else '未知'}")
    print(f"[lightrag] doc_status: {stats}")
    if spent and done:
        per_page = spent / done
        print(f"[lightrag] 单页成本 ≈ ¥{per_page:.3f} → 百页外推 ≈ ¥{per_page*100:.2f}"
              "（不含 DashScope embedding）")
    for f in failures[:5]:
        print(f"[lightrag]   异常: {f['page_id']} {f['error'][:120]}")

    report = {
        "tier": "lightrag",
        "status": "pilot" if args.max_docs else "full",
        "corpus": os.path.relpath(CORPUS, REPO).replace("\\", "/"),
        "work_dir": args.work_dir,
        "pages_attempted": len(pages),
        "pages_inserted_ok": done,
        "pages_skipped_already_processed": skipped,
        "failures": failures[:50],
        "stop_reason": stop_reason,
        "balance_before": bal0, "balance_after": bal1, "deepseek_spent_cny": spent,
        "cost_per_page_cny": round(spent / done, 4) if (spent and done) else None,
        "extrapolated_full_cny": round(spent / done * len(pages), 2) if (spent and done) else None,
        "doc_status": stats,
        "chunk_opts": "lightrag 1.5.6 legacy 默认（size=1200 / overlap=100）",
        "config": {"llm_model": "deepseek-v4-flash",
                   "embedding_model": config.embedding.model,
                   "embedding_dim": config.embedding.dimension,
                   "embedding_batch_num": 8},
        "elapsed_sec": round(time.time() - t0, 1),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    os.makedirs(args.work_dir, exist_ok=True)
    with io.open(os.path.join(args.work_dir, "build_report.json"), "w",
                 encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[lightrag] 报告已写 {args.work_dir}/build_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
