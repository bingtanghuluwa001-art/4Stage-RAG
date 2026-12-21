"""Unified baseline runner for ours / naive_rag / text2sql / base_llm."""

import argparse
import io
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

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
        for line in io.open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()

import chromadb

from src.constants import COLLECTION_NAME, CHROMA_DIR, GRAPH_FILE, META_FILE
from src.data_module import DataModule
from src.embedder import DashScopeEmbedder
from src.graph_store import GraphStore
from src.qa_engine import QaEngine
from src.retriever import HybridRetriever
from src.utils import Config

MODEL_CFG = {
    "deepseek": None,  
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
             "api_key": "DASHSCOPE_API_KEY", "model": "qwen-plus"},
    "glm": {"base_url": "https://open.bigmodel.cn/api/paas/v4",
            "api_key": "GLM_API_KEY", "model": "glm-4-plus"},
    "gpt4o_mini": {"base_url": "https://api.openai.com/v1",
                   "api_key": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
}


def load_index(config: Config):
    client = chromadb.PersistentClient(path=str(os.path.join(REPO, CHROMA_DIR)))
    collection = client.get_collection(COLLECTION_NAME)
    graph = GraphStore.load(str(os.path.join(REPO, "data", GRAPH_FILE)))
    with open(os.path.join(REPO, "data", META_FILE), "rb") as f:
        page_meta = pickle.load(f)
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "",
    )
    return collection, graph, page_meta, embedder


def resolve_model(model: str, config: Config) -> dict:
    
    if model == "deepseek":
        return None
    mc = MODEL_CFG.get(model)
    if not mc:
        raise SystemExit(f"未知模型: {model}（可选 deepseek/qwen/gpt4o_mini）")
    key = os.environ.get(mc["api_key"]) or ""
    if not key:
        raise SystemExit(f"模型 {model} 需要环境变量 {mc['api_key']}（.env 配置）")
    return {"base_url": mc["base_url"], "api_key": key,
            "model": mc["model"], "temperature": 0.3}


def answer_ours(engine, retriever, question: str, batch_no: str = None) -> dict:
    retrieval = retriever.retrieve(question)
    return engine.answer(question, retrieval, batch_no=batch_no)


def answer_text2sql(engine, dm, question: str) -> dict:
    
    result = dm.query_data(question, sql_generator=engine._generate_sql)
    if not result.matched:
        return {"answer": "（NL2SQL 未查到结果）", "tokens_used": {},
                "error": f"nl2sql_no_result: {result.error[:80] if result.error else ''}"}
    block = dm.format_block(result)
    return {"answer": block, "tokens_used": {}}


def answer_base_llm(client, model, question: str) -> dict:
    
    
    
    
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system",
                   "content": "你是白酒工艺专家，请直接回答用户问题，不要输出推理过程。"
                             "回答中必须输出："
                             "「传导链：XX → YY → ZZ」（起点根因到现象的因果传导，"
                             "2-4 个环节、顺序因果、环节为具体异常词）。"},
                  {"role": "user", "content": question}],
        temperature=0.3, max_tokens=4000,
    )
    return {"answer": resp.choices[0].message.content or "", "tokens_used": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["ours", "naive_rag", "text2sql", "base_llm",
                                         "predict_ablate"],
                    required=True)
    ap.add_argument("--model", choices=list(MODEL_CFG), default="deepseek")
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--out", default="paper_run.json")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1, help="并发路数（W5 全量用 4）")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="每 N 题增量落盘到 <out>.part（崩溃止损；--resume 续跑）")
    ap.add_argument("--resume", action="store_true",
                    help="从 <out>.part 已有题号继续（跳过已完成题，不重烧 API）")
    ap.add_argument("--no-coverage", action="store_true",
                    help="禁用 LLM 覆盖/低置信裁决（coverage_judge=False）——"
                         "基线隔离用：裁决是 ours 的置信度校准贡献，naive 基线"
                         "重跑 D 时禁用（2026-08-29）")
    ap.add_argument("--naive-all-prompt", action="store_true",
                    help="naive 全 prompt 隔离（A/B 也走自带——验证影响，2026-08-30）")
    ap.add_argument("--no-instance", action="store_true",
                    help="禁用实例层召回（instance_recall=False）——"
                         "case 消融用：同引擎关实例层对照（2026-08-29）")
    ap.add_argument("--temperature", type=float, default=None,
                    help="覆盖生成温度（默认 config 0.3；case 评测可复现用 0，"
                         "2026-08-31）")
    args = ap.parse_args()

    config = Config.from_yaml(str(os.path.join(REPO, "config.yaml")))
    if args.no_coverage:
        config.retrieval.coverage_judge = False
    if args.temperature is not None:
        config.llm.temperature = args.temperature
    model_cfg = resolve_model(args.model, config)
    print(f"系统={args.system} 模型={args.model} 覆盖={model_cfg or 'config.llm'}")

    _data = yaml.safe_load(io.open(args.question_file, encoding="utf-8")) or []
    
    questions = _data.get("items", _data) if isinstance(_data, dict) else _data
    if args.limit:
        questions = questions[:args.limit]
    print(f"题目: {len(questions)}")

    
    dm = DataModule(config.data_module, config.vault.path)
    dm.ensure_ready()
    engine = QaEngine(config, model_config=model_cfg,
                      instance_recall=(args.system != "naive_rag"
                                       and not args.no_instance))
    
    
    if args.system == "naive_rag":
        engine._naive_prompt = True
        if getattr(args, 'naive_all_prompt', False):
            engine._naive_all_prompt = True

    if args.system in ("ours", "naive_rag"):
        collection, graph, page_meta, embedder = load_index(config)
        retriever = HybridRetriever(config, collection, graph, page_meta, embedder,
                                    naive_mode=(args.system == "naive_rag"))
        if args.system == "ours":
            retriever.build_bm25_index()
        
        
        
        try:
            import openai.resources.chat          # noqa
            import openai.resources.embeddings    # noqa: F401
            embedder.encode("预热")
        except Exception as e:
            print(f"[run_baselines] 预热失败（继续）: {e}", flush=True)

    items = []
    done_ids: set[str] = set()
    t0 = time.time()
    out_path = os.path.join(REPO, "eval", "results", os.path.basename(args.out))
    part_path = out_path + ".part"

    if args.resume and os.path.exists(part_path):
        
        
        
        part = json.load(io.open(part_path, encoding="utf-8"))
        items = [it for it in part.get("items", [])
                 if it.get("answer") and not it.get("error")]
        done_ids = {it["id"] for it in items}
        print(f"恢复 {len(items)} 题（已跳过），继续剩余 {len(questions) - len(items)} 题",
              flush=True)

    def checkpoint():
        
        if not args.checkpoint_every:
            return
        tmp = {"meta": {"system": args.system, "model": args.model,
                        "question_file": args.question_file,
                        "date": "2026-08-25",
                        "elapsed_s": round(time.time() - t0, 1)},
               "items": items}
        with io.open(part_path, "w", encoding="utf-8") as f:
            json.dump(tmp, f, ensure_ascii=False, indent=1)

    def run_one(q, i):
        qid = q.get("id", f"q{i}")
        qtext = q.get("question", "")
        if qid in done_ids:
            return None  
        print(f"[{i}/{len(questions)}] {qid} ...", flush=True)
        item = {"id": qid, "question": qtext}
        try:
            if args.system in ("ours", "naive_rag"):
                
                
                
                
                
                _gold = q.get("gold") or {}
                if not isinstance(_gold, dict):
                    _gold = {}
                batch_no = q.get("batch") or \
                    (q.get("source_lineage") or {}).get("batch") or \
                    _gold.get("source_lineage", {}).get("batch")
                res = answer_ours(engine, retriever, qtext, batch_no=batch_no)
            elif args.system == "predict_ablate":
                
                
                from src.reranker import RetrievalResult
                batch_no = (q.get("gold") or {}).get("source_lineage", {}).get("batch")
                stub = RetrievalResult(question_type="diagnostic", hits=[],
                                       fallback=False, fallback_candidates=[])
                res = engine.answer(qtext, stub, batch_no=batch_no)
            elif args.system == "text2sql":
                res = answer_text2sql(engine, dm, qtext)
            else:
                from openai import OpenAI
                import httpx
                client = OpenAI(api_key=model_cfg["api_key"] if model_cfg else
                                os.environ.get("DEEPSEEK_API_KEY") or config.llm.api_key,
                                base_url=(model_cfg["base_url"] if model_cfg else
                                          config.llm.base_url),
                                timeout=httpx.Timeout(60.0, connect=10.0), max_retries=1)
                res = answer_base_llm(client, model_cfg["model"] if model_cfg else
                                      config.llm.model, qtext)
            item["answer"] = res.get("answer", "")
            item["tokens_used"] = res.get("tokens_used", {})
            if res.get("error"):
                item["error"] = res["error"]
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            item["answer"] = ""
        return item

    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, it in enumerate(ex.map(
                    lambda t: run_one(*t),
                    [(q, i) for i, q in enumerate(questions, 1)]), 1):
                if it is not None:
                    items.append(it)
                if args.checkpoint_every and i % args.checkpoint_every == 0:
                    checkpoint()
    else:
        for i, q in enumerate(questions, 1):
            it = run_one(q, i)
            if it is not None:
                items.append(it)
            if args.checkpoint_every and i % args.checkpoint_every == 0:
                checkpoint()

    out = {"meta": {"system": args.system, "model": args.model,
                    "question_file": args.question_file,
                    "date": "2026-08-25", "elapsed_s": round(time.time() - t0, 1)},
           "items": items}
    
    
    out_path = os.path.join(REPO, "eval", "results", os.path.basename(args.out))
    with io.open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    errs = sum(1 for it in items if it.get("error"))
    print(f"完成: {len(items)} 题, {errs} 错误, 耗时 {out['meta']['elapsed_s']}s → {out_path}")


if __name__ == "__main__":
    main()
