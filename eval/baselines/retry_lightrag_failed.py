"""Retry documents that failed during LightRAG index construction."""

import argparse
import asyncio
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.chdir(REPO)

CORPUS = os.path.join(HERE, "_corpus", "corpus_v1.jsonl")
CONFIG_PATH = os.path.join(REPO, "config.yaml")
WORK_DIR = "./baseindex/lightrag"

_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())


def load_corpus() -> dict:
    out = {}
    with io.open(CORPUS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["page_id"]] = r["text"]
    return out


def clean_dups() -> int:
    
    p = os.path.join(WORK_DIR, "kv_store_doc_status.json")
    d = json.load(io.open(p, encoding="utf-8"))
    dups = [k for k in d if k.startswith("dup-")]
    if dups:
        for k in dups:
            del d[k]
        json.dump(d, io.open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return len(dups)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    corpus = load_corpus()
    status_path = os.path.join(WORK_DIR, "kv_store_doc_status.json")
    st = json.load(io.open(status_path, encoding="utf-8"))
    targets = [pid for pid in corpus if (st.get(pid) or {}).get("status") == "failed"]
    print(f"[retry] 语料 {len(corpus)} 页；doc_status 中 failed 且在语料内: {len(targets)}")
    for t in targets:
        err = str(((st.get(t) or {}).get("metadata") or {}).get("error")
                  or (st.get(t) or {}).get("error_msg") or "")[:90]
        print(f"    {t}\n        {err}")
    n_dups = len([k for k in st if k.startswith("dup-")])
    print(f"[retry] 另有 {n_dups} 条 dup-* 噪声条目待清理")
    if args.dry_run or not targets:
        return 0

    from lightrag import LightRAG
    from lightrag.llm.openai import openai_complete_if_cache
    from lightrag.utils import EmbeddingFunc
    from src.embedder import DashScopeEmbedder
    from src.utils import Config

    config = Config.from_yaml(CONFIG_PATH)
    ds_key = os.environ.get("DEEPSEEK_API_KEY") or config.llm.api_key
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "")

    async def embedding_func(texts):
        import numpy as np
        return np.vstack([embedder.encode(t) for t in texts])

    async def llm_func(prompt, system_prompt=None, **kwargs):
        return await openai_complete_if_cache(
            model="deepseek-v4-flash", prompt=prompt, system_prompt=system_prompt,
            base_url=config.llm.base_url, api_key=ds_key, **kwargs)

    rag = LightRAG(working_dir=WORK_DIR, llm_model_func=llm_func,
                   embedding_func=EmbeddingFunc(
                       embedding_dim=config.embedding.dimension, max_token_size=8192,
                       func=embedding_func, model_name=config.embedding.model),
                   embedding_batch_num=8)
    asyncio.run(rag.initialize_storages())

    t0 = time.time()
    for pid in targets:
        print(f"[retry] 删除派生数据: {pid}", flush=True)
        try:
            r = asyncio.run(rag.adelete_by_doc_id(pid))
            print(f"[retry]   删除结果: {getattr(r, 'status', r)}", flush=True)
        except Exception as e:
            print(f"[retry]   删除异常（继续）: {type(e).__name__}: {str(e)[:120]}", flush=True)
        try:
            rag.insert(corpus[pid], ids=pid, file_paths=f"10.wiki/{pid}.md")
            print(f"[retry]   重新插入完成", flush=True)
        except Exception as e:
            print(f"[retry]   !! 重新插入失败: {type(e).__name__}: {str(e)[:150]}", flush=True)

    n = clean_dups()
    st = json.load(io.open(status_path, encoding="utf-8"))
    import collections
    print(f"[retry] 已清理 {n} 条 dup-* 噪声")
    print(f"[retry] 最终 doc_status: {dict(collections.Counter(v.get('status') for v in st.values()))}"
          f"（总 {len(st)}）")
    print(f"[retry] 耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
