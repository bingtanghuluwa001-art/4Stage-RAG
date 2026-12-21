"""Offline retrieval evaluation on the golden evaluation set."""

import argparse
import json
import os
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path

import chromadb
import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))


env_file = PROJECT_DIR / ".env"
if env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()

from src.constants import COLLECTION_NAME, CHROMA_DIR, GRAPH_FILE, META_FILE
from src.embedder import DashScopeEmbedder
from src.graph_store import GraphStore
from src.retriever import HybridRetriever
from src.utils import Config

GOLDEN_SET = PROJECT_DIR / "eval" / "golden_set.yaml"
CATEGORIES = ["fact", "multi-hop", "alias", "no-answer", "conflicting", "diagnostic"]


def _ndcg_at_k(top_pages: list[str], gold: set[str], k: int) -> float:
    
    import math
    dcg = sum(1.0 / math.log2(i + 2)
              for i, p in enumerate(top_pages[:k]) if p in gold)
    idcg = sum(1.0 / math.log2(i + 2)
               for i in range(min(k, len(gold))))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def load_index(config: Config):
    
    client = chromadb.PersistentClient(path=str(PROJECT_DIR / CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    graph = GraphStore.load(str(PROJECT_DIR / "data" / GRAPH_FILE))
    with open(PROJECT_DIR / "data" / META_FILE, "rb") as f:
        page_meta = pickle.load(f)
    embedder = DashScopeEmbedder(
        model_name=config.embedding.model,
        dimension=config.embedding.dimension,
        cache_path=config.embedding.cache_path if config.embedding.cache_enabled else "",
    )
    return collection, graph, page_meta, embedder


def _match_expected(expected: str, all_vals: str) -> bool:
    
    if expected in all_vals:
        return True
    try:
        en = float(expected)
        nums = re.findall(r"\d+\.?\d*", all_vals)
        return any(float(v) == en for v in nums)
    except ValueError:
        return False


def evaluate_data(questions: list[dict], config) -> list[dict]:
    
    from src.data_module import DataModule
    dm = DataModule(config.data_module, config.vault.path)
    dm.ensure_ready()
    rows = []
    for q in questions:
        try:
            result = dm.query_data(q["question"], sql_generator=None)
            exp_raw = q.get("expected") or ""
            expected = exp_raw if isinstance(exp_raw, list) else [str(exp_raw)]
            expected = [str(e) for e in expected if str(e)]
            correct = False
            if result.matched and expected:
                all_vals = " | ".join(
                    str(v) for row in result.rows for v in row.values())
                correct = all(_match_expected(e, all_vals) for e in expected)
            row = {
                "id": q["id"], "question": q["question"],
                "matched": result.matched, "table": result.table,
                "n_rows": len(result.rows), "expected": expected,
                "correct": correct,
            }
            if result.error:
                row["error"] = result.error
            rows.append(row)
        except Exception as e:
            rows.append({"id": q["id"], "question": q["question"],
                         "matched": False, "correct": False, "error": str(e)})
    return rows


def evaluate(questions: list[dict], retriever: HybridRetriever,
             top_k: int) -> list[dict]:
    
    rows = []
    for q in questions:
        try:
            result = retriever.retrieve(q["question"])
        except Exception as e:
            rows.append({
                "id": q["id"], "question": q["question"],
                "category": q["category"], "error": str(e),
            })
            continue

        top_pages = [h.page_id for h in result.hits[:top_k]]
        top_scores = [round(h.score, 3) for h in result.hits[:top_k]]
        gold = set(q.get("gold_page_ids") or [])

        
        evidence = q.get("evidence") or []
        ev_coverage = None
        ev_missing = []
        if evidence and not result.fallback:
            ctx = result.context or ""
            ev_missing = [t for t in evidence if t not in ctx]
            ev_coverage = round(1 - len(ev_missing) / len(evidence), 4)

        recall = precision = None
        if gold:
            hit_gold = [p for p in top_pages if p in gold]
            recall = len(hit_gold) / len(gold)
            precision = len(hit_gold) / top_k

        mrr = 0.0
        for i, pid in enumerate(top_pages, 1):
            if pid in gold:
                mrr = 1.0 / i
                break

        rows.append({
            "id": q["id"],
            "question": q["question"],
            "category": q["category"],
            "gold": sorted(gold),
            "top_hits": top_pages,
            "top_scores": top_scores,
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
            "ndcg@10": _ndcg_at_k(top_pages, gold, 10) if gold else None,
            "evidence": evidence,
            "evidence_coverage": ev_coverage,
            "evidence_missing": ev_missing,
            "fallback": result.fallback,
            "fallback_reason": result.fallback_reason,
        })
    return rows


def aggregate(rows: list[dict], top_k: int) -> dict:
    
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {"overall": {}, "by_category": {}}
    ok = [r for r in rows if "error" not in r]

    
    data_rows = [r for r in rows if "matched" in r]
    if data_rows:
        summary["data_module"] = {
            "n": len(data_rows),
            "matched": sum(1 for r in data_rows if r.get("matched")),
            "correct": sum(1 for r in data_rows if r.get("correct")),
        }

    
    ev_rows = [r for r in ok if r.get("evidence_coverage") is not None]
    if ev_rows:
        summary["evidence"] = {
            "n": len(ev_rows),
            "coverage": mean([r["evidence_coverage"] for r in ev_rows]),
            "full": sum(1 for r in ev_rows if r["evidence_coverage"] == 1.0),
        }

    
    na = [r for r in ok if r.get("category") == "no-answer"]
    summary["rejection_rate"] = round(
        sum(1 for r in na if not r["top_hits"]) / len(na), 4) if na else None

    recallable = [r for r in ok if r.get("category") != "no-answer"
                  and r.get("recall") is not None]
    summary["overall"] = {
        "n": len(recallable),
        f"recall@{top_k}": mean([r["recall"] for r in recallable]),
        f"precision@{top_k}": mean([r["precision"] for r in recallable]),
        "mrr": mean([r["mrr"] for r in recallable]),
        "ndcg@10": mean([r["ndcg@10"] for r in recallable]),
    }

    for cat in CATEGORIES:
        crows = [r for r in recallable if r["category"] == cat]
        if crows:
            summary["by_category"][cat] = {
                "n": len(crows),
                f"recall@{top_k}": mean([r["recall"] for r in crows]),
                f"precision@{top_k}": mean([r["precision"] for r in crows]),
                "mrr": mean([r["mrr"] for r in crows]),
                "ndcg@10": mean([r["ndcg@10"] for r in crows]),
            }
    return summary


def print_report(rows: list[dict], summary: dict, top_k: int):
    
    ok = [r for r in rows if "error" not in r]
    print(f"\n===== 检索评测报告 (top-k={top_k}, {len(ok)}/{len(rows)} 题成功) =====")
    o = summary["overall"]
    print(f"总体: Recall@{top_k}={o[f'recall@{top_k}']}  "
          f"Precision@{top_k}={o[f'precision@{top_k}']}  MRR={o['mrr']}  "
          f"nDCG@10={o['ndcg@10']}  "
          f"(no-answer 拒绝率 {summary['rejection_rate']})")
    print("\n按类别:")
    for cat, m in summary["by_category"].items():
        print(f"  {cat:<12} n={m['n']:<2} Recall@{top_k}={m[f'recall@{top_k}']}  "
              f"Precision@{top_k}={m[f'precision@{top_k}']}  MRR={m['mrr']}  "
              f"nDCG@10={m['ndcg@10']}")

    print("\n逐题明细（gold 未命中标 ✗）:")
    for r in ok:
        if r["category"] == "no-answer":
            mark = "✓" if not r["top_hits"] else "✗(误召回)"
            print(f"  [{r['id']}] {mark} {r['question'][:40]}")
            continue
        recalled = [p for p in r["top_hits"] if p in set(r["gold"])]
        mark = "✓" if recalled else "✗"
        missing = [g for g in r["gold"] if g not in r["top_hits"]]
        print(f"  [{r['id']}] {mark} {r['question'][:40]}")
        if missing:
            print(f"        未召回: {', '.join(missing)}")
    print()


def compare_baseline(summary: dict, top_k: int,
                     gate: float = 0.02) -> list[str]:
    
    base_path = PROJECT_DIR / "eval" / "results" / "baseline.json"
    if not base_path.exists():
        return []
    base = json.loads(base_path.read_text(encoding="utf-8"))["summary"]

    warnings = []
    metric = f"recall@{top_k}"

    def diff(cur, old):
        return (cur - old) if (cur is not None and old is not None) else 0.0

    overall_old = base.get("overall", {}).get(metric)
    d = diff(summary["overall"][metric], overall_old)
    if d < -gate:
        warnings.append(f"⚠ 总体 Recall@{top_k} 回归 {d:.4f} (基线 {overall_old})")
    else:
        print(f"对比基线: 总体 Recall@{top_k} {summary['overall'][metric]} "
              f"(基线 {overall_old})，无回归（阈值 ±2%）")

    for cat, m in summary["by_category"].items():
        bm = base.get("by_category", {}).get(cat, {})
        cd = diff(m[metric], bm.get(metric))
        if cd < -gate:
            warnings.append(f"ℹ {cat} Recall@{top_k} 下降 {cd:.4f}"
                            f" (基线 {bm[metric]}) — 小样本，建议复核")

    if warnings:
        print("\n".join(warnings))
    return warnings


def main():
    parser = argparse.ArgumentParser(description="Golden Eval Set 检索评测")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category", choices=CATEGORIES, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="只跑前 N 题（冒烟测试）")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    questions = yaml.safe_load(GOLDEN_SET.read_text(encoding="utf-8"))
    if args.category:
        questions = [q for q in questions if q["category"] == args.category]
    if args.limit:
        questions = questions[:args.limit]
    
    data_questions = [q for q in questions if q.get("answer_path") == "data"]
    questions = [q for q in questions if q.get("answer_path") != "data"]
    print(f"加载评测集: {len(questions)} 题检索 + {len(data_questions)} 题数据模块"
          f" (golden_set.yaml)")

    collection, graph, page_meta, embedder = load_index(config)
    retriever = HybridRetriever(config, collection, graph, page_meta, embedder)
    retriever.build_bm25_index()
    retriever.reranker.warmup()  

    rows = evaluate(questions, retriever, args.top_k)
    data_rows = evaluate_data(data_questions, config) if data_questions else []
    summary = aggregate(rows + data_rows, args.top_k)
    print_report(rows, summary, args.top_k)
    if data_rows:
        print(f"\n== 数据模块判分（{len(data_rows)} 题） ==")
        for r in data_rows:
            print(f"  [{r['id']}] 模板命中: {r.get('matched')} | "
                  f"答案正确: {r.get('correct')} (期望 {r.get('expected')}) | "
                  f"{r.get('table','')} {r.get('n_rows',0)} 行 | {r.get('error','')}")
    compare_baseline(summary, args.top_k)

    
    ev = summary.get("evidence")
    if ev:
        print(f"\n证据覆盖率: {ev['coverage']:.1%}（{ev['full']}/{ev['n']} 题全覆盖）")
        misses = [r for r in rows if r.get("evidence_missing")]
        for r in misses:
            print(f"  [证据缺失] {r['id']} 缺: {r['evidence_missing']}")

    
    out_dir = PROJECT_DIR / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{ts}.json"
    out_path.write_text(
        json.dumps({"top_k": args.top_k, "summary": summary, "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()
