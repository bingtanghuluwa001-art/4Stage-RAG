"""Unified runner for baseline tiers 0/1/2 (excluding ours)."""

import argparse
import io
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.chdir(REPO)





if os.environ.get("PYTHONHASHSEED") != "0":
    print("[run_tier] PYTHONHASHSEED 未固定 → 自动以 =0 重新执行（检索层跨进程不可复现）",
          flush=True)
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np
import yaml

from src.utils import Config
from src.embedder import DashScopeEmbedder

CONFIG_PATH = os.path.join(REPO, "config.yaml")
QUESTIONS = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")
BASEINDEX = os.environ.get("BAIJIU_BASEINDEX") or "./baseindex"  

TOP_K = 10                 
CTX_BUDGET_TOKENS = 6000   
CTX_BUDGET_CHARS = 9000    
GEN_MODEL = "deepseek-v4-flash"
GEN_TEMPERATURE = 0.3
GEN_MAX_TOKENS = 8000




SYSTEM_PROMPT = "你是白酒酿造领域的问答助手，依据给定的资料回答问题。"
USER_TEMPLATE = """【资料】
{evidence}

【问题】
{question}

【要求】直接回答问题；不要复述资料原文；涉及数值时给出具体数字。"""






#



HYDE_PROMPT_DATA = """你是白酒生产数据检索助手。用户会问一个关于生产台账的问题。
请生成 3 行文本，用于**检索**（不是回答问题），每行以「标签：」开头：
假设答案：如果知道答案，台账里对应的记录会怎么写（含可能的时间、指标名、工序名与数值的形态；不确定的具体数值用 X 代替）
同义改写：把这个问题换一种问法
关键词：只列关键的时间词、指标名、工序名，用空格分隔
不要输出任何其他内容。"""

HYDE_PROMPT_KB = """你是白酒酿造领域的检索助手。用户会问一个关于工艺、概念或异常诊断的问题。
请生成 4 行文本，用于**检索**（不是回答问题），每行以「标签：」开头：
假设答案：如果知道答案，知识库里对应的段落会怎么写（含可能的关键术语、工序名、指标名的形态；不确定的具体数值用 X 代替）
同义改写A：把这个问题换一种问法（偏术语、书面的问法）
同义改写B：再换一种问法（偏口语、或从相邻概念切入的问法）
关键词：只列关键术语、工序名、指标名，用空格分隔
不要输出任何其他内容。"""

_hyde_client = None


def hyde_query_texts(question: str, kind: str = "kb") -> list[str]:
    
    global _hyde_client
    prompt = HYDE_PROMPT_DATA if kind == "data" else HYDE_PROMPT_KB
    if _hyde_client is None:
        from openai import OpenAI
        cfg = Config.from_yaml(CONFIG_PATH)
        _hyde_client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY") or cfg.llm.api_key,
            base_url=cfg.llm.base_url)
    for attempt in (1, 2):
        try:
            r = _hyde_client.chat.completions.create(
                model=GEN_MODEL, temperature=0.3, max_tokens=3000,
                messages=[{"role": "user", "content": prompt + "\n\n问题：" + question}])
            out = []
            for line in (r.choices[0].message.content or "").splitlines():
                t = line.strip().lstrip("*-• ").strip()
                
                
                t = re.sub(r"^\**\s*(标签\s*[:：]\s*)?\**(假设答案|同义改写[AB]?|关键词)\**\s*[:：]\s*",
                           "", t)
                t = t.replace("**", "").strip()
                if t:
                    out.append(t)
            if out:
                return out[:5]
        except Exception as e:
            print(f"[hyde] 调用异常（第 {attempt} 次）：{type(e).__name__} {str(e)[:80]}", flush=True)
    print(f"[hyde] ⚠️ 退化为原问题（两次都没拿到查询文本）：{question[:40]}", flush=True)
    return [question]


def rrf_fuse_ranked(ranked: list, k: int = 60):
    
    rrf, rep, seen_in_list = {}, {}, set()
    for li, lst in enumerate(ranked):
        best = {}
        for rank, (key, payload, _s) in enumerate(lst):
            if key not in best:          
                best[key] = rank
                rep.setdefault(key, (key, payload))
        for key, rank in best.items():
            rrf[key] = rrf.get(key, 0.0) + 1.0 / (k + rank + 1)
    order = sorted(rrf, key=lambda x: -rrf[x])
    return [(rep[x][0], rep[x][1], rrf[x]) for x in order]



class TierRetriever:
    

    def __init__(self, tier: str, config: Config):
        self.tier = tier
        self.config = config
        self._emb = None
        self._cache = {}

    def search(self, question: str, k: int = TOP_K):
        if self.tier == "bm25":
            return self._bm25(question, k)
        if self.tier == "llamaindex":
            return self._llamaindex(question, k)
        if self.tier == "haystack":
            return self._haystack(question, k)
        raise ValueError(f"未知档位: {self.tier}")

    def _haystack(self, q, k):
        
        base = self._haystack_raw(q, k)
        if os.environ.get("BAIJIU_TIER2_HYDE") != "1":
            return base
        
        
        
        
        
        
        
        dense_fused = rrf_fuse_ranked(
            [base] + [self._haystack_raw(t, k) for t in hyde_query_texts(q, kind="kb")])
        return rrf_fuse_ranked([dense_fused, self._haystack_bm25(q, k)])[:k]

    def _haystack_bm25(self, q, k):
        
        import jieba
        from rank_bm25 import BM25Okapi
        if "hs_bm25" not in self._cache:
            import chromadb
            cli = chromadb.PersistentClient(path=os.path.join(BASEINDEX, "haystack", "chroma"))
            got = cli.get_collection("haystack_corpus").get(include=["documents", "metadatas"])
            docs, metas = got["documents"], got["metadatas"]
            toks = [[t.strip().lower() for t in jieba.cut(d, cut_all=False) if t.strip()]
                    for d in docs]
            self._cache["hs_bm25"] = (BM25Okapi(toks), docs, metas)
        bm, docs, metas = self._cache["hs_bm25"]
        qt = [t.strip().lower() for t in jieba.cut(q, cut_all=False) if t.strip()]
        scores = bm.get_scores(qt)
        order = np.argsort(scores)[::-1][:k]
        return [(metas[i]["page_id"], docs[i], float(scores[i])) for i in order]

    
    def _bm25(self, q, k):
        import pickle
        import jieba
        from rank_bm25 import BM25Okapi
        if "bm25" not in self._cache:
            with open(os.path.join(BASEINDEX, "bm25", "bm25.pkl"), "rb") as f:
                bm = pickle.load(f)
            bm["index"] = BM25Okapi(bm["tokenized"])
            self._cache["bm25"] = bm
            pages = {}
            _cp = os.environ.get("BAIJIU_CORPUS") or os.path.join(
                HERE, "_corpus", "corpus_v1.jsonl")   
            with io.open(_cp, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        pages[r["page_id"]] = r["text"]
            self._cache["pages"] = pages
        bm = self._cache["bm25"]
        toks = [t.strip().lower() for t in jieba.cut(q, cut_all=False) if t.strip()]
        scores = bm["index"].get_scores(toks)
        order = np.argsort(scores)[::-1][:k]
        pages = self._cache["pages"]
        return [(bm["page_ids"][i], pages[bm["page_ids"][i]], float(scores[i])) for i in order]

    
    def _llamaindex(self, q, k):
        import faiss
        if "li" not in self._cache:
            self._cache["li"] = {
                "index": faiss.read_index(os.path.join(BASEINDEX, "llamaindex", "index.faiss")),
                "rows": [json.loads(l) for l in io.open(
                    os.path.join(BASEINDEX, "llamaindex", "chunks.jsonl"),
                    encoding="utf-8") if l.strip()],
            }
        li = self._cache["li"]
        qv = self._embedder().encode(q)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32").reshape(1, -1)
        sims, idxs = li["index"].search(qv, k)
        return [(li["rows"][i]["page_id"], li["rows"][i]["text"], float(s))
                for s, i in zip(sims[0], idxs[0])]

    
    def _haystack_raw(self, q, k):
        import chromadb
        if "hs" not in self._cache:
            cli = chromadb.PersistentClient(path=os.path.join(BASEINDEX, "haystack", "chroma"))
            self._cache["hs"] = cli.get_collection("haystack_corpus")
        col = self._cache["hs"]
        qv = self._embedder().encode(q)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32").tolist()
        res = col.query(query_embeddings=[qv], n_results=k,
                        include=["documents", "metadatas", "distances"])
        return [(md["page_id"], doc, 1.0 - float(dist))          
                for doc, md, dist in zip(res["documents"][0], res["metadatas"][0],
                                         res["distances"][0])]

    def _embedder(self):
        if self._emb is None:
            self._emb = DashScopeEmbedder(
                model_name=self.config.embedding.model,
                dimension=self.config.embedding.dimension,
                cache_path=self.config.embedding.cache_path
                if self.config.embedding.cache_enabled else "")
        return self._emb



class LightRAGTier:
    

    MODE = "mix"
    WORK_DIR = "./baseindex/lightrag"

    
    
    
    
    
    
    
    
    BUDGET = {"top_k": 40, "chunk_top_k": 2,
              "max_entity_tokens": 1000, "max_relation_tokens": 1000,
              "max_total_tokens": 4000}

    def __init__(self, config: Config):
        import asyncio
        from lightrag import LightRAG
        from lightrag.llm.openai import openai_complete_if_cache
        from lightrag.utils import EmbeddingFunc
        from src.embedder import DashScopeEmbedder

        ds_key = os.environ.get("DEEPSEEK_API_KEY") or config.llm.api_key
        embedder = DashScopeEmbedder(
            model_name=config.embedding.model, dimension=config.embedding.dimension,
            cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "")

        async def embedding_func(texts):
            return np.vstack([embedder.encode(t) for t in texts])

        async def llm_func(prompt, system_prompt=None, **kwargs):
            return await openai_complete_if_cache(
                model=GEN_MODEL, prompt=prompt, system_prompt=system_prompt,
                base_url=config.llm.base_url, api_key=ds_key, **kwargs)

        self.rag = LightRAG(
            working_dir=self.WORK_DIR, llm_model_func=llm_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=config.embedding.dimension, max_token_size=8192,
                func=embedding_func, model_name=config.embedding.model),
            embedding_batch_num=8)
        asyncio.run(self.rag.initialize_storages())

    def answer(self, question: str):
        from lightrag import QueryParam
        t0 = time.time()
        ctx = self.rag.query(question, param=QueryParam(
            mode=self.MODE, only_need_context=True, **self.BUDGET))
        ans = self.rag.query(question, param=QueryParam(mode=self.MODE, **self.BUDGET))
        return str(ans or ""), str(ctx or ""), round(time.time() - t0, 1)



class SharedDataRetriever:
    

    K_CANDIDATES = 300

    def __init__(self, tier: str, config: Config):
        self.tier = tier
        self.config = config
        self._cache = {}
        self._client = None          

    def _load(self):
        if "rows" not in self._cache:
            rows = []
            with io.open(os.path.join(HERE, "_data", "chunks.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
            self._cache["rows"] = rows
        return self._cache["rows"]

    def search(self, question: str, k: int = None):
        k = k or self.K_CANDIDATES
        rows = self._load()
        if self.tier == "bm25":
            import jieba
            from rank_bm25 import BM25Okapi
            if "bm25" not in self._cache:
                toks = [[t.strip().lower() for t in jieba.cut(r["text"], cut_all=False) if t.strip()]
                        for r in rows]
                self._cache["bm25"] = (BM25Okapi(toks), toks)
            bm, _ = self._cache["bm25"]
            q = [t.strip().lower() for t in jieba.cut(question, cut_all=False) if t.strip()]
            scores = bm.get_scores(q)
            order = np.argsort(scores)[::-1][:k]
            return [(rows[i]["page_id"], rows[i]["text"], float(scores[i])) for i in order]

        
        
        
        
        if self.tier == "haystack":
            return self._dense_hyde(question, k)

        
        if "vec" not in self._cache:
            self._cache["vec"] = np.load(os.path.join(HERE, "_data", "embeddings.npy"))
        V = self._cache["vec"]
        qv = self._embedder().encode(question)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32")
        sims = V @ qv
        order = np.argsort(sims)[::-1][:k]
        return [(rows[i]["page_id"], rows[i]["text"], float(sims[i])) for i in order]

    def _embedder(self):
        if "emb" not in self._cache:
            self._cache["emb"] = DashScopeEmbedder(
                model_name=self.config.embedding.model,
                dimension=self.config.embedding.dimension,
                cache_path=self.config.embedding.cache_path
                if self.config.embedding.cache_enabled else "")
        return self._cache["emb"]

    
    def _query_texts(self, question: str):
        return hyde_query_texts(question, kind="data")

    def _dense_hyde(self, question: str, k: int):
        
        if "vec" not in self._cache:
            self._cache["vec"] = np.load(os.path.join(HERE, "_data", "embeddings.npy"))
        V = self._cache["vec"]
        emb = self._embedder()
        ranked = []
        for qt in self._query_texts(question):
            qv = emb.encode(qt)
            qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32")
            ranked.append(np.argsort(V @ qv)[::-1][:k])
        rrf: dict[int, float] = {}
        for lst in ranked:
            for rank, idx in enumerate(lst):
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
        order = sorted(rrf, key=lambda i: -rrf[i])[:k]
        rows = self._load()
        return [(rows[i]["page_id"], rows[i]["text"], float(rrf[i])) for i in order]



class Generator:
    def __init__(self):
        from openai import OpenAI
        cfg = Config.from_yaml(CONFIG_PATH)
        self.client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or cfg.llm.api_key,
                             base_url=cfg.llm.base_url)

    def answer(self, question: str, evidence: str) -> dict:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    evidence=evidence or "（无检索到的资料）", question=question)}]
        try:
            r = self.client.chat.completions.create(
                model=GEN_MODEL, messages=msgs, temperature=GEN_TEMPERATURE,
                max_tokens=GEN_MAX_TOKENS)
            ch = r.choices[0]
            u = r.usage
            return {"answer": ch.message.content or "",
                    "finish_reason": ch.finish_reason,
                    "tokens_used": {"prompt": getattr(u, "prompt_tokens", 0),
                                    "completion": getattr(u, "completion_tokens", 0)},
                    "error": None}
        except Exception as e:
            return {"answer": "", "finish_reason": "error", "tokens_used": {},
                    "error": f"{type(e).__name__}: {str(e)[:200]}"}


def assemble_context(hits: list[tuple[str, str, float]]):
    
    parts, used, pages_in, binding = [], 0, [], False
    for pid, text, _s in hits:
        if used >= CTX_BUDGET_CHARS:
            binding = True
            break
        remain = CTX_BUDGET_CHARS - used
        piece = text if len(text) <= remain else text[:remain]
        if len(text) > remain:
            binding = True
        parts.append(f"[来源: {pid}]\n{piece}")
        used += len(piece)
        pages_in.append(pid)
    return "\n\n".join(parts), used, pages_in, binding


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True,
                    choices=["bm25", "llamaindex", "haystack", "lightrag"])
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    out_path = args.out or os.path.join(REPO, "eval", "results", f"tier_{args.tier}.json")
    dump_path = args.dump or os.path.join(REPO, "eval", "results", f"tier_{args.tier}_dump.jsonl")

    config = Config.from_yaml(CONFIG_PATH)
    data = yaml.safe_load(io.open(args.questions, encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    if args.limit:
        items = items[:args.limit]

    
    done = {}
    if os.path.exists(out_path):
        try:
            prev = json.load(io.open(out_path, encoding="utf-8"))
            
            
            recs = (prev.get("items") or prev.get("results") or []) if isinstance(prev, dict) else prev
            done = {r["id"]: r for r in recs}
            print(f"[{args.tier}] 续跑：已有 {len(done)} 条")
        except Exception as e:
            print(f"[{args.tier}] 旧结果读取失败（忽略）: {e}")

    retriever = None if args.tier == "lightrag" else TierRetriever(args.tier, config)
    shared = None
    gen = None
    lr = None

    results = list(done.values())
    t0 = time.time()
    for i, it in enumerate(items, 1):
        qid, q, cls = it["id"], it["question"], it.get("class", "A")
        if qid in done:
            continue
        if gen is None:
            gen = Generator()
        rec = {"id": qid, "question": q, "cls": cls}

        if args.tier == "lightrag":
            if lr is None:
                lr = LightRAGTier(config)
            ans_text, ev, secs = lr.answer(q)
            rec.update({"retrieval": {"mode": "framework_native",
                                      "query_mode": LightRAGTier.MODE,
                                      "note": "LightRAG 自带检索+生成；上下文由 only_need_context 单独取回"},
                        "n_pages_retrieved": None, "n_pages_in_ctx": None,
                        "ctx_chars": len(ev), "ctx_budget_binding": None,
                        "framework_seconds": secs})
            
            
            
            
            out = {"answer": ans_text, "finish_reason": "framework", "tokens_used": {},
                   "error": None if ans_text.strip() else
                            "EmptyAnswer: 框架返回空答案（检索或生成失败，常见于连接中断）"}
        elif cls == "B":
            if shared is None:
                shared = SharedDataRetriever(args.tier, config)
            hits = shared.search(q)
            ev, used, pages_in, binding = assemble_context(hits)
            rec.update({"retrieval": {"mode": "shared_data_corpus",
                                      "candidates": len(hits),
                                      "k_rule": "B 类按预算内尽量多取（不套 top-k=10）"},
                        "n_pages_retrieved": len({h[0] for h in hits}),
                        "n_pages_in_ctx": len(set(pages_in)),
                        "ctx_chars": used, "ctx_budget_binding": binding})
            out = gen.answer(q, ev)
        else:
            hits = retriever.search(q)
            ev, used, pages_in, binding = assemble_context(hits)
            rec.update({"retrieval": {"mode": "tier_library", "top_k": TOP_K},
                        "n_pages_retrieved": len({h[0] for h in hits}),
                        "n_pages_in_ctx": len(set(pages_in)),
                        "ctx_chars": used, "ctx_budget_binding": binding})
            out = gen.answer(q, ev)
        rec.update({"answer": out["answer"], "tokens_used": out["tokens_used"],
                    "error": out["error"], "gen_finish_reason": out["finish_reason"],
                    "answer_chars": len(out["answer"])})
        results.append(rec)

        # dump hook（v2 §5.1）
        with io.open(dump_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": qid, "system": args.tier, "class": cls,
                                "context": ev, "ctx_chars": rec["ctx_chars"],
                                "ctx_budget_chars": CTX_BUDGET_CHARS,
                                "ctx_budget_binding": rec["ctx_budget_binding"],
                                "n_pages_retrieved": rec["n_pages_retrieved"],
                                "n_pages_in_ctx": rec["n_pages_in_ctx"],
                                "gen_finish_reason": rec["gen_finish_reason"],
                                "answer_chars": rec["answer_chars"]},
                               ensure_ascii=False) + "\n")

        if i % 5 == 0 or i == len(items):        
            tmp = out_path + ".part"
            with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"tier": args.tier, "items": results,
                           "meta": {"elapsed_sec": round(time.time() - t0, 1),
                                    "model": GEN_MODEL, "top_k": TOP_K,
                                    "ctx_budget_chars": CTX_BUDGET_CHARS,
                                    "prompt_shared": True,
                                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}},
                          f, ensure_ascii=False, indent=1)
            os.replace(tmp, out_path)
            print(f"[{args.tier}] {i}/{len(items)} 已落盘（{len(results)} 条）", flush=True)

    print(f"[{args.tier}] 完成：{len(results)} 条 → {os.path.relpath(out_path, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
