# -*- coding: utf-8 -*-
"""End-to-end ablation batch runner."""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


if os.environ.get("PYTHONHASHSEED") != "0":
    print("[ablation] PYTHONHASHSEED 未固定 → 自动以 =0 重新执行", flush=True)
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

_ENV = os.path.join(REPO, ".env")
if os.path.exists(_ENV):
    for _line in io.open(_ENV, encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

import yaml                                                       # noqa: E402
from src.utils import Config                                      # noqa: E402
from src.data_module import DataModule                            # noqa: E402
from src.qa_engine import QaEngine                                # noqa: E402
from src.retriever import HybridRetriever                         # noqa: E402
from eval.run_baselines import load_index, answer_ours            # noqa: E402

ABLATIONS = ("baseline", "scep", "gate", "gate1", "gate2", "coverage", "dataprompt",
             "strip", "datalayer", "domain")


def apply_switch(kind: str, config, engine):
    
    if kind == "baseline":
        
        
        return "（无开关：完整系统，用于补 refusal_path 等字段）"
    if kind == "scep":
        engine._naive_prompt = True          
        return "engine._naive_prompt=True（诊断分支退回 NAIVE_PROMPT）"
    if kind == "gate":
        
        config.retrieval.reject_threshold = -1.0
        _patch_gate2()
        return ("retrieval.reject_threshold=-1（门1 恒不触发）"
                "+ _distinctive_absent→False（门2 恒不触发）")
    if kind == "gate1":
        
        
        config.retrieval.reject_threshold = -1.0
        return "retrieval.reject_threshold=-1（门1 分数门恒不触发，门2 保留）"
    if kind == "gate2":
        _patch_gate2()
        return "_distinctive_absent→False（门2 特征词门恒不触发，门1 保留）"
    if kind == "coverage":
        config.retrieval.coverage_judge = False   # qa_engine.py:657/763
        return "retrieval.coverage_judge=False（路径 3 失效）"
    if kind == "strip":
        _patch_strip()
        return ("上下文级剥离：mermaid + `[[…]]` + `[关联:]`/`[异常判定:]`/`[异常关键词:]"
                "（索引与检索不动；保留 `[页面:]/[类型:]/[标签:]`）")
    if kind == "datalayer":
        _patch_datalayer(config)
        return ("范式替换：数据层改文本检索（共享台账语料 45,480 条 · 300 候选 + 9000 字符预算）"
                "——三处补丁：_run_data_query / 结果块标题 / data 分支 prompt")
    if kind == "dataprompt":
        
        
        from src import qa_engine as QE
        old = QE.DATA_PROMPT
        s = old.index("### 3. 数据不存在时的拒答")
        e = old.index("### 4. 口径说明")
        clause = ("### 3. 数据不存在时的处理（消融版：**不拒答**）\n\n"
                  "当「结构化数据结果」块显示无结果时，**仍须基于检索上下文与你的知识"
                  "给出尽可能具体的回答**，不得以「数据库未收录」为由拒绝作答。\n\n")
        QE.DATA_PROMPT = old[:s] + clause + old[e:]
        return "DATA_PROMPT §3「数据不存在时的拒答（硬规则）」→「不拒答」（其余逐字保留）"
    if kind == "domain":
        raise SystemExit(
            "档 ④（领域化检索加权）需先实现「症状词注入」关闭位点——"
            "type_bias/table_bonus/rerank.* 可配置，但 keyword_match_diagnostics\n"
            "的注入点（retriever.py:511-517）目前无开关。见方案 §五。")
    raise SystemExit("未知档: " + kind)


class _SharedCorpusRetriever:
    

    K_CANDIDATES = 300
    BUDGET_CHARS = 9000

    def __init__(self, config):
        self.config = config
        self._rows = None
        self._vec = None
        self._emb = None

    def _load(self):
        import numpy as np
        base = os.path.join(REPO, "eval", "baselines", "_data")
        if self._rows is None:
            self._rows = []
            with io.open(os.path.join(base, "chunks.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self._rows.append(json.loads(line))
            self._vec = np.load(os.path.join(base, "embeddings.npy"))
        return self._rows, self._vec

    def _embedder(self):
        if self._emb is None:
            from src.embedder import DashScopeEmbedder
            self._emb = DashScopeEmbedder(
                model_name=self.config.embedding.model,
                dimension=self.config.embedding.dimension,
                cache_path=self.config.embedding.cache_path
                if self.config.embedding.cache_enabled else "")
        return self._emb

    def search(self, question: str):
        import numpy as np
        rows, V = self._load()
        qv = self._embedder().encode(question)
        qv = (qv / (np.linalg.norm(qv) or 1.0)).astype("float32")
        sims = V @ qv
        order = np.argsort(sims)[::-1][:self.K_CANDIDATES]
        parts, used = [], 0
        for i in order:
            if used >= self.BUDGET_CHARS:
                break
            piece = rows[i]["text"]
            remain = self.BUDGET_CHARS - used
            if len(piece) > remain:
                piece = piece[:remain]
            parts.append("[来源: %s]\n%s" % (rows[i].get("page_id", "?"), piece))
            used += len(piece)
        return "\n\n".join(parts), {"n_candidates": int(len(order)),
                                    "ctx_chars": used,
                                    "source": "shared_corpus_text_retrieval"}




DATA_PROMPT_ABL = """你是白酒生产数据分析助手。用户问的是生产数据（具体批次/时段/指标的实际数值），\
请基于「检索到的台账记录」块作答。

---

## 回答规则

1. 直接回答问题；**只有记录中出现的数值才可引用，禁止编造或外推**（如用 5 月数据推算 6 月）；
2. 说明数据口径（时段、粒度、统计范围），必要时说明缺失字段；
3. 若记录不足以回答，如实说明缺口。
"""


def _patch_datalayer(config):
    
    from src import qa_engine as QE
    if getattr(QE.QaEngine, "_datalayer_patched", False):
        return
    retr = _SharedCorpusRetriever(config)

    def _run_data_query(self, query, retrieval):
        if retrieval.question_type != "data":
            return None, None
        return retr.search(query)

    _orig_build = QE.QaEngine._build_user_message

    def _build_user_message(self, query, retrieval, data_block=None):
        msg = _orig_build(self, query, retrieval, data_block)
        return (msg
                .replace("## 结构化数据结果（生产数据库）",
                         "## 检索到的台账记录（文本检索，非 SQL）")
                .replace("（结构化数据查询无结果：数据库中没有该时段/批次的记录。）",
                         "（文本检索未取到相关台账记录。）"))

    _orig_branch = QE.QaEngine._select_system_branch

    def _select_system_branch(self, retrieval, query):
        if retrieval.question_type == "data":
            return DATA_PROMPT_ABL
        return _orig_branch(self, retrieval, query)

    QE.QaEngine._run_data_query = _run_data_query
    QE.QaEngine._build_user_message = _build_user_message
    QE.QaEngine._select_system_branch = _select_system_branch
    QE.QaEngine._datalayer_patched = True


def _patch_strip():
    
    from src import qa_engine as QE
    from eval.strip_ablation import strip_context

    if getattr(QE.QaEngine, "_strip_patched", False):
        return
    _orig = QE.QaEngine._build_user_message

    def _build_user_message(self, query, retrieval, data_block=None):
        for attr in ("context", "fallback_context"):
            txt = getattr(retrieval, attr, "") or ""
            if txt:
                new, stats, _ = strip_context(txt)
                setattr(retrieval, attr, new)
                self._strip_stats = stats
        return _orig(self, query, retrieval, data_block)

    QE.QaEngine._build_user_message = _build_user_message
    QE.QaEngine._strip_patched = True


def _patch_gate2():
    
    from src import retriever as R
    if getattr(R.HybridRetriever, "_ablate_gate2_patched", False):
        return
    R.HybridRetriever._ablate_gate2_orig = R.HybridRetriever._distinctive_absent
    R.HybridRetriever._distinctive_absent = lambda self, q, k, c: False
    R.HybridRetriever._ablate_gate2_patched = True


def verify_switch(kind: str, config, engine):
    
    import types
    lines = []
    if kind == "scep":
        diag = types.SimpleNamespace(question_type="diagnostic", fallback=False, hits=[1])
        branch = engine._select_system_branch(diag, "乙酸乙酯不达标怎么排查")
        name = "NAIVE_PROMPT" if branch.startswith("你是白酒工艺专家") else "DIAGNOSTIC_PROMPT"
        lines.append(f"engine._naive_prompt = {engine._naive_prompt}")
        lines.append(f"诊断题命中的分支 = {name}  （预期 NAIVE_PROMPT）")
    if kind in ("gate", "gate1", "gate2"):
        from src import retriever as R
        lines.append(f"retrieval.reject_threshold = {config.retrieval.reject_threshold}"
                     "（门1 判据 `best_score < 阈值`）")
        if getattr(R.HybridRetriever, "_ablate_gate2_patched", False):
            r = R.HybridRetriever.__new__(R.HybridRetriever)   
            got = R.HybridRetriever._distinctive_absent(r, "q", ["k"], [])
            lines.append(f"_distinctive_absent(...) 返回 {got}（门2 已打补丁：预期 False）")
            lines.append(f"原函数已保留 = {hasattr(R.HybridRetriever, '_ablate_gate2_orig')}")
        else:
            lines.append("_distinctive_absent = **原实现**（门2 保留，未打补丁）")
    if kind == "datalayer":
        import types
        import src.qa_engine as QE
        lines.append("三处补丁已装 = %s（预期 True）"
                     % getattr(QE.QaEngine, "_datalayer_patched", False))
        lines.append("(a) _run_data_query 已换 = %s"
                     % (QE.QaEngine._run_data_query.__name__ == "_run_data_query"))
        stub = types.SimpleNamespace(question_type="data", context="（空）", hits=[],
                                     fallback=False, fallback_context="")
        msg = engine._build_user_message("2025年1月的成本控制率是多少？", stub, None)
        lines.append("(b) 结果块标题已换 = %s；旧标题已消失 = %s"
                     % ("## 检索到的台账记录（文本检索，非 SQL）" in msg,
                        "## 结构化数据结果（生产数据库）" not in msg))
        branch = engine._select_system_branch(stub, "2025年1月的成本控制率是多少？")
        lines.append("(c) data 分支 = %s（预期 DATA_PROMPT_ABL）"
                     % ("DATA_PROMPT_ABL" if "检索到的台账记录" in branch else "!! 未替换"))
        import numpy as np
        vp = os.path.join(str(REPO), "eval", "baselines", "_data", "embeddings.npy")
        lines.append("    语料向量 %s（预期 (45480, 1024)）"
                     % (str(np.load(vp, mmap_mode="r").shape) if os.path.exists(vp) else "缺失!"))
    if kind == "strip":
        import src.qa_engine as QE
        from eval.strip_ablation import strip_context
        demo = "[页面: p] [关联: a, b] [异常判定: x]" + "正文" + "```mermaid" + "flowchart LR" + "```" + "见 [[10.wiki/diagnostics/01-xx]]"
        new, st, kept = strip_context(demo)
        lines.append("剥离补丁已装 = %s（预期 True）" % getattr(QE.QaEngine, "_strip_patched", False))
        lines.append("样例剥离量 = %s" % {k: v for k, v in st.items() if v})
        lines.append("mermaid 已移除 = %s；[关联:] 已移除 = %s；[页面:] 保留 = %s"
                     % ("mermaid" not in new, "[关联:" not in new, "[页面:" in new))
    if kind == "dataprompt":
        from src import qa_engine as QE
        patched = "消融版：**不拒答**" in QE.DATA_PROMPT
        kept = "### 4. 口径说明" in QE.DATA_PROMPT and "## 输出格式" in QE.DATA_PROMPT
        lines.append(f"DATA_PROMPT 已替换 §3 = {patched}（预期 True）")
        lines.append(f"其余段落保留（§4 口径说明 + 输出格式）= {kept}（预期 True）")
        lines.append(f"原 §3 拒答硬规则已移除 = {'数据不存在时的拒答' not in QE.DATA_PROMPT}")
    if kind == "coverage":
        lines.append(f"retrieval.coverage_judge = {getattr(config.retrieval, 'coverage_judge', True)}（预期 False）")
        lines.append("　→ qa_engine.py:657 与 :763 两处守卫均读该值")
    if kind == "domain":
        lines.append("type_bias = %s" % (config.retrieval.type_bias or {}))
        lines.append("table_bonus = %s" % config.retrieval.table_bonus)
        lines.append("rerank.type_bonus = %s" % config.rerank.type_bonus)
        lines.append("rerank.table_bonus = %s" % config.rerank.table_bonus)
        lines.append("⚠️ 症状词置顶（retriever.py:511-517）无开关，尚未关闭")
    print("── 开关核验（零成本）──")
    for ln in lines:
        print("   " + ln)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", required=True, choices=ABLATIONS)
    ap.add_argument("--verify-only", action="store_true",
                    help="只做开关核验（零成本，不生成）")
    ap.add_argument("--classes", nargs="+", default=["C"])
    ap.add_argument("--per-subtype", type=int, default=0,
                    help="每子类取前 N 题（按 id 排序）；0 = 全量")
    ap.add_argument("--limit", type=int, default=0, help="整体截断（按 id 排序）")
    ap.add_argument("--ids", nargs="+", default=None,
                    help="只跑指定题号（如 A-006 A-038），用于定向补跑")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    bank = yaml.safe_load(io.open(
        REPO / "eval" / "question_bank" / "paper_eval_set.yaml", encoding="utf-8"))["items"]
    qs = sorted([q for q in bank if q["id"][0] in args.classes], key=lambda q: q["id"])

    if args.per_subtype:
        picked, seen = [], {}
        for q in qs:
            st = q.get("subtype", "-")
            if seen.get(st, 0) < args.per_subtype:
                picked.append(q)
                seen[st] = seen.get(st, 0) + 1
        qs = sorted(picked, key=lambda q: q["id"])
    if args.ids:
        want = {x.strip() for x in args.ids}
        qs = sorted([q for q in bank if q["id"] in want], key=lambda q: q["id"])
    if args.limit:
        qs = qs[:args.limit]

    done_items, done_ids = [], set()
    if args.resume:
        
        for _p in (Path(args.out), Path(args.out).with_suffix(".part.json")):
            if _p.exists():
                prev = json.load(io.open(_p, encoding="utf-8"))
                done_items = prev.get("items", [])
                done_ids = {x["id"] for x in done_items}
                print(f"  [resume] 从 {_p.name} 读入 {len(done_ids)} 题")
                break
        qs = [q for q in qs if q["id"] not in done_ids]
        print(f"  [resume] 剩余 {len(qs)} 题")

    from collections import Counter
    classes_used = sorted({q["id"][0] for q in qs}) or args.classes
    print(f"档 {args.ablate} · 类 {classes_used} · 本批 {len(qs)} 题 "
          f"{dict(sorted(Counter(q.get('subtype', '-') for q in qs).items()))}")

    config = Config.from_yaml("config.yaml")
    DataModule(config.data_module, config.vault.path).ensure_ready()
    engine = QaEngine(config, model_config=None, instance_recall=True)
    desc = apply_switch(args.ablate, config, engine)
    print("开关：" + desc + "\n" + "-" * 60)
    verify_switch(args.ablate, config, engine)
    if args.verify_only:
        print("（--verify-only：核验完毕，未生成任何答案）")
        return
    print("-" * 60)

    collection, graph, page_meta, embedder = load_index(config)
    retriever = HybridRetriever(config, collection, graph, page_meta, embedder)
    retriever.build_bm25_index()
    retriever.reranker.warmup()

    
    ckpt = Path(args.out).with_suffix(".part.json")
    meta = {"ablation": args.ablate, "switch": desc, "classes": classes_used,
            "ids": args.ids,
            "harness": "QaEngine(config, None, instance_recall=True)（与冻结 ours 同源）",
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "partial": True, "date": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _flush(items):
        ckpt.write_text(json.dumps({"meta": meta, "items": items},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    items, t0 = list(done_items), time.time()
    for i, q in enumerate(qs, 1):
        batch = (q.get("gold") or {}).get("source_lineage", {}).get("batch")
        tq = time.time()
        try:
            res = answer_ours(engine, retriever, q["question"], batch_no=batch)
            ans = res.get("answer", "") or ""
            tk = res.get("tokens_used", {})
            rp = res.get("reasoning_path") or {}
            strip_stats = getattr(engine, "_strip_stats", None)
            err = None if ans.strip() else "EmptyAnswer"
        except Exception as e:                                    # noqa: BLE001
            ans, tk, rp, err = "", {}, {}, f"{type(e).__name__}: {e}"
        
        
        
        
        
        
        items.append({"id": q["id"], "question": q["question"],
                      "answer": ans, "tokens_used": tk, "error": err,
                      "fallback_used": rp.get("fallback_used"),
                      "fallback_reason": rp.get("fallback_reason", ""),
                      "low_confidence": rp.get("low_confidence", False),
                      "refusal_path": rp.get("refusal_path", ""),
                      "coverage_verdict": rp.get("coverage_verdict", ""),
                      "strip_stats": strip_stats})
        _flush(items)
        print(f"  [{i}/{len(qs)}] {q['id']} {round(time.time()-tq,1)}s "
              f"{len(ans)}字 {'' if not err else '⚠'+err}", flush=True)

    Path(args.out).write_text(json.dumps(
        {"meta": {"ablation": args.ablate, "switch": desc,
                  "classes": args.classes, "n": len(items),
                  "harness": "QaEngine(config, None, instance_recall=True)（与冻结 ours 同源）",
                  "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                  "config_frozen_check": "跑前须核对 config.yaml 与冻结跑批一致",
                  "date": time.strftime("%Y-%m-%d %H:%M:%S")},
         "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [x["id"] for x in items if x["error"]]
    print("-" * 60)
    print(f"→ {args.out}  {len(items)} 题  {round(time.time()-t0)}s  "
          f"失败 {len(bad)} {bad[:5]}")


if __name__ == "__main__":
    main()
