"""Four-stage hybrid retrieval engine."""

import os
import re
import yaml
import numpy as np
from collections import defaultdict

import jieba
import jieba.analyse
from rank_bm25 import BM25Okapi

from src.utils import Config
from src.constants import DIAGNOSTIC_TRIGGERS, LIGHT_TYPES, HEAVY_TYPES
from src.embedder import DashScopeEmbedder
from src.graph_store import GraphStore
from src.reranker import (
    ScoredChunk, ExpandedHit, RetrievalResult,
    Reranker, assemble_context,
)





DOMAIN_WORDS = ["高级醇", "糊化度", "小曲清香", "川法小曲", "固态发酵",
                "入池温度", "入温", "顶温", "优级酒", "产酯酵母",
                "根霉", "乙乳比", "降杂提质", "基酒品质", "汽爆",
                "糖化菌", "泡粮", "润粮",
                "杂醇油", "正丙醇", "乙酸乙酯", "乳酸乙酯", "糟油味",
                "培菌糖化", "粉心", "升温异常", "优级率", "重大", "标准值"]
for _word in DOMAIN_WORDS:
    jieba.add_word(_word)


def extract_keywords(query: str, top_k: int = 5) -> list[str]:
    
    return jieba.analyse.extract_tags(query, topK=top_k)


def expand_synonyms(keywords: list[str], synonym_map: dict) -> list[str]:
    
    expanded = set(keywords)
    for kw in keywords:
        if kw in synonym_map:
            for syn in synonym_map[kw]:
                expanded.add(syn)
    return list(expanded)


def generate_query_variants(query: str, keywords: list[str],
                            synonym_map: dict, max_variants: int = 3) -> list[str]:
    
    variants = [query]

    
    synonyms = expand_synonyms(keywords, synonym_map)
    if len(synonyms) > len(keywords):
        variants.append(" ".join(synonyms))

    
    if len(keywords) >= 2:
        variants.append(" ".join(keywords[:5]))

    return variants[:max_variants]






_DATA_TIME_PATTERNS = [
    re.compile(r"\d+\s*[月年周]"),   
    re.compile(r"月份|季度|半年|批次|窖池|班次|班组|最近|上次|本周|这周|本月|这个月|当前|最新|今天|昨天"),
]


_DATA_METRIC_WORDS = [
    "温度", "水分", "酸度", "出酒率", "优级率", "主体酒率", "吨酒耗粮",
    "吨酒耗水", "吨酒耗电", "成本控制率", "人均产量", "综合能耗",
    "安全事故", "污水达标",
    "含量", "产量", "指标", "数值", "数据", "记录", "浓度", "酒率",
]

_DATA_QUERY_WORDS = ["多少", "是多少", "情况", "怎么样", "查", "查询",
                     "几条", "多少条", "总共", "合计", "一共",
                     "平均", "最高", "最低", "分别", "哪个", "数据"]

_DATA_PRESCRIPTIVE_WORDS = ["合适", "应该", "标准", "规范", "最佳", "要求", "范围"]

def is_data_query(query: str) -> str:
    
    if any(p.search(query) for p in _DATA_TIME_PATTERNS) and (
        any(w in query for w in _DATA_QUERY_WORDS)
    ) and not any(w in query for w in _DATA_PRESCRIPTIVE_WORDS):
        return True
    return False


def classify_question(query: str) -> str:
    
    
    if is_data_query(query):
        return "data"
    
    if is_diagnostic_query(query):
        return "diagnostic"
    if any(w in query for w in ["如何", "怎么", "怎样", "方法", "手段", "途径",
                                "操作", "步骤", "流程"]):
        return "how"
    elif any(w in query for w in ["什么", "什么是", "定义", "含义", "是指"]):
        return "what"
    elif any(w in query for w in ["对比", "区别", "差异", "比较", "哪个更好",
                                  "优缺点", "优劣"]):
        return "compare"
    elif any(w in query for w in ["为什么", "原因", "机理", "机制", "原理"]):
        return "why"
    else:
        return "fact"





def is_diagnostic_query(query: str) -> bool:
    
    return any(t in query for t in DIAGNOSTIC_TRIGGERS)


def keyword_match_diagnostics(query: str, page_meta: dict) -> list[ScoredChunk]:
    
    results = []
    for pid, meta in page_meta.items():
        if meta.get("type") != "diagnostic":
            continue
        symptoms = meta.get("symptom_keywords") or meta.get("tags") or []
        full_text = meta.get("full_text", "")
        hits = [k for k in symptoms if k and len(k) >= 2 and k in query]
        if not hits:
            continue
        results.append(ScoredChunk(
            chunk_id=f"{pid}__0",
            page_id=pid,
            score=0.85,  
            metadata={"page_id": pid, "page_type": "diagnostic",
                      "section_title": "根因图谱", "section_index": 0,
                      "total_sections": 1, "has_table": True},
            text=full_text[:500],
        ))
    results.sort(key=lambda x: x.score, reverse=True)
    return results[:5]


def tokenize_bm25(text: str) -> list[str]:
    
    return [t.lower() for t in jieba.cut_for_search(text)
            if len(t.strip()) >= 2]


def bm25_retrieve(query: str, chunks_data: list[dict],
                  bm25_index, top_k: int = 10) -> list[ScoredChunk]:
    
    if bm25_index is None:
        return []
    q_tokens = tokenize_bm25(query)
    if not q_tokens:
        return []

    scores = bm25_index.get_scores(q_tokens)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in ranked:
        if score <= 0 or len(results) >= top_k:
            break
        chunk = chunks_data[idx]
        results.append(ScoredChunk(
            chunk_id=chunk["id"],
            page_id=chunk["page_id"],
            score=score,
            metadata=chunk.get("metadata", {}),
            text=chunk.get("text", ""),
        ))
    return results


def rrf_fuse(dense: list[ScoredChunk], sparse: list[ScoredChunk],
             k: int = 60, top_k: int = 10,
             dense_weight: float = 1.0, sparse_weight: float = 0.5) -> list[ScoredChunk]:
    
    rrf: dict[str, float] = {}
    rep: dict[str, ScoredChunk] = {}
    seen_dense: set[str] = set()
    seen_sparse: set[str] = set()

    for rank, c in enumerate(dense):
        if c.page_id in seen_dense:
            continue
        seen_dense.add(c.page_id)
        rrf[c.page_id] = dense_weight / (k + rank + 1)
        rep[c.page_id] = c
    for rank, c in enumerate(sparse):
        if c.page_id in seen_sparse:
            continue  
        seen_sparse.add(c.page_id)
        rrf[c.page_id] = rrf.get(c.page_id, 0.0) + sparse_weight / (k + rank + 1)
        rep.setdefault(c.page_id, c)

    scale = (k + 1) / (dense_weight + sparse_weight)
    fused = []
    for pid, rrf_score in sorted(rrf.items(),
                                 key=lambda kv: kv[1], reverse=True):
        c = rep[pid]
        c.score = min(rrf_score * scale, 1.0)
        fused.append(c)
        if len(fused) >= top_k:
            break
    return fused




class HybridRetriever:
    

    def __init__(self, config: Config, chroma_collection, graph: GraphStore,
                 page_meta: dict, embedder: DashScopeEmbedder,
                 naive_mode: bool = False, refusal_judge=None):
        
        self.config = config
        self.chroma = chroma_collection
        self.graph = graph
        self.page_meta = page_meta
        self.embedder = embedder
        self.naive_mode = naive_mode
        self._refusal_judge = refusal_judge

        
        synonym_path = os.path.join(os.getcwd(), config.fallback.synonym_map_path)
        self.synonym_map = {}
        if os.path.exists(synonym_path):
            with open(synonym_path, "r", encoding="utf-8") as f:
                self.synonym_map = yaml.safe_load(f) or {}

        self.reranker = Reranker(config, graph=graph)

        
        from src.causal_graph import CausalGraph
        self.causal_graph = CausalGraph(config.vault.path)

        
        self._bm25_data: list[dict] = []
        self._bm25 = None
        
        self._term_df: dict[str, int] = {}
        self._n_chunks: int = 0

    def build_bm25_index(self):
        
        try:
            if self.chroma.count() == 0:
                return
        except Exception:
            return  
        try:
            results = self.chroma.get(include=["documents", "metadatas"])
            self._bm25_data = []
            for i, doc_id in enumerate(results["ids"]):
                self._bm25_data.append({
                    "id": doc_id,
                    "text": results["documents"][i] if results["documents"] else "",
                    "page_id": results["metadatas"][i].get("page_id", ""),
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                })
            if self._bm25_data:
                tokenized = [tokenize_bm25(d["text"]) for d in self._bm25_data]
                self._bm25 = BM25Okapi(tokenized)
                
                df: dict[str, int] = defaultdict(int)
                for toks in tokenized:
                    for t in set(toks):
                        df[t] += 1
                self._term_df = df
                self._n_chunks = len(tokenized)
        except Exception:
            self._bm25 = None  

    
    _QUERY_STOPWORDS = {
        "哪些", "什么", "为啥", "为什么", "如何", "怎么", "怎样", "多少",
        "作用", "影响", "标准", "方法", "原因", "原理", "过程", "机制",
        "范围", "要求", "定义", "含义", "区别", "对比", "好坏", "优劣",
        "咋", "是啥", "咋整", "咋办", "咋弄", "咋回事", "咋回事儿",
        "有哪些", "怎么办", "怎么处理", "什么原因", "有哪些作用",
        "多少度", "几度", "是多少", "有关系", "多大",
    }

    
    _CAUSAL_QUERY_WORDS = ("为什么", "为啥", "导致", "引起", "引发", "怎么会", "咋会")
    
    _CHAIN_HEAD_WORDS = ("停电", "停汽", "放假", "旅游")
    _CAUSAL_ANCHOR_PID = "diagnostics/00-全工序因果网络"

    def _inject_causal_anchor(self, query: str, qtype: str,
                              chunks: list[ScoredChunk]) -> None:
        
        chain_head = any(w in query for w in self._CHAIN_HEAD_WORDS)
        causal_word = any(w in query for w in self._CAUSAL_QUERY_WORDS)
        if not chain_head and not causal_word:
            return
        if qtype not in ("why", "diagnostic", "fact", "what", "how", "alias"):
            return
        if causal_word and not chain_head and \
                not any(c.metadata.get("page_type") == "diagnostic" for c in chunks):
            return  
        if any(c.page_id == self._CAUSAL_ANCHOR_PID for c in chunks):
            return
        meta = self.page_meta.get(self._CAUSAL_ANCHOR_PID, {})
        chunks.insert(1, ScoredChunk(
            chunk_id=f"{self._CAUSAL_ANCHOR_PID}__0",
            page_id=self._CAUSAL_ANCHOR_PID,
            score=0.75,
            metadata={"page_id": self._CAUSAL_ANCHOR_PID, "page_type": "diagnostic",
                      "section_title": "全工序因果网络", "section_index": 0,
                      "total_sections": 1, "has_table": True},
            text=(meta.get("full_text") or "")[:800],
        ))

    def _bm25_agrees_dense(self, keywords: list[str],
                           chunks: list[ScoredChunk]) -> bool:
        
        if self._bm25 is None or not chunks:
            return False
        sparse = self._bm25_retrieve(
            " ".join(expand_synonyms(keywords, self.synonym_map)))
        if not sparse:
            return False
        return sparse[0].page_id == chunks[0].page_id

    def _distinctive_absent(self, query: str, keywords: list[str],
                            chunks: list[ScoredChunk]) -> bool:
        
        if not self._term_df or not self._n_chunks:
            return False
        
        
        df_thresh = 0.25 * self._n_chunks
        distinctive = [k for k in keywords
                       if k not in self._QUERY_STOPWORDS
                       and self._term_df.get(k, 0) < df_thresh and len(k) >= 2]
        if not distinctive:
            return False  
        
        
        if len(query) <= 10 and all(self._term_df.get(k, 0) == 0 for k in keywords):
            return False
        
        
        top_terms = sorted(distinctive, key=lambda k: self._term_df.get(k, 0))[:2]
        haystack = "\n".join(c.text or "" for c in chunks[:5])
        
        
        if chunks:
            top_full = self.page_meta.get(chunks[0].page_id, {}).get("full_text", "")
            if top_full:
                haystack += "\n" + top_full[:6000]
        absent = []
        for t in top_terms:
            variants = expand_synonyms([t], self.synonym_map)
            if not any(v in haystack for v in variants):
                absent.append(t)
        if len(top_terms) >= 2 and len(absent) == len(top_terms):
            return True
        
        if len(top_terms) == 1 and absent and chunks and max(c.score for c in chunks) < 0.70:
            return True
        return False

    def _fallback_with_candidates(self, qtype: str, reason: str,
                                  chunks: list,
                                  keywords: list[str] = None) -> RetrievalResult:
        
        if (chunks and keywords and self.config.fallback.bm25_enabled
                and self._bm25 is not None):
            sparse_query = " ".join(expand_synonyms(keywords, self.synonym_map))
            
            
            chunks = rrf_fuse(chunks, self._bm25_retrieve(sparse_query),
                              k=self.config.retrieval.rrf_k,
                              top_k=self.config.retrieval.top_k * 2,
                              sparse_weight=self.config.retrieval.rrf_sparse_weight)
        candidates = self._expand_small_to_large(chunks) if chunks else []
        ctx = ""
        if candidates:
            ctx = assemble_context(
                candidates, self.page_meta,
                max_tokens=self.config.context.max_tokens,
                max_graph_chars=self.config.context.max_graph_chars,
            )
        return RetrievalResult(
            hits=[], context="", question_type=qtype,
            fallback=True, fallback_reason=reason,
            fallback_candidates=candidates, fallback_context=ctx,
        )

    def retrieve(self, query: str) -> RetrievalResult:
        
        
        keywords = extract_keywords(query)
        variants = generate_query_variants(
            query, keywords, self.synonym_map,
            max_variants=self.config.retrieval.multi_query_variants)
        qtype = classify_question(query)

        
        chunks = self._vector_retrieve(variants, qtype=qtype)

        
        if getattr(self, "naive_mode", False):
            chunks = self._vector_retrieve([query], qtype="fact")[
                :self.config.retrieval.top_k]
            direct_hits = self._expand_small_to_large(chunks)
            context = assemble_context(
                direct_hits, self.page_meta,
                max_tokens=self.config.context.max_tokens,
                max_graph_chars=self.config.context.max_graph_chars,
            )
            return RetrievalResult(
                hits=direct_hits,
                context=context,
                question_type=qtype,
                direct_count=len(direct_hits),
                graph_count=0,
                fallback=False,
            )

        
        
        
        
        
        
        if chunks:
            best_score = max(c.score for c in chunks)
            if best_score < self.config.retrieval.reject_threshold:
                if not self._bm25_agrees_dense(keywords, chunks):
                    return self._fallback_with_candidates(
                        qtype, "below_reject_threshold", chunks, keywords)
            if self._distinctive_absent(query, keywords, chunks):
                return self._fallback_with_candidates(
                    qtype, "distinctive_term_missing", chunks, keywords)

        
        if qtype == "diagnostic":
            diag_chunks = keyword_match_diagnostics(query, self.page_meta)
            
            existing_pids = {c.page_id for c in chunks}
            for dc in diag_chunks:
                if dc.page_id not in existing_pids:
                    chunks.insert(0, dc)

        
        
        
        self._inject_causal_anchor(query, qtype, chunks)

        
        
        if self.config.fallback.bm25_enabled and self._bm25 is not None:
            sparse_query = " ".join(expand_synonyms(keywords, self.synonym_map))
            chunks = rrf_fuse(chunks, self._bm25_retrieve(sparse_query),
                              k=self.config.retrieval.rrf_k,
                              top_k=self.config.retrieval.top_k,
                              sparse_weight=self.config.retrieval.rrf_sparse_weight)

        
        if not chunks:
            return self._fallback_with_candidates(qtype, "no_results", chunks)

        
        direct_hits = self._expand_small_to_large(chunks)

        
        neighbor_hits = self._graph_expand(direct_hits, query)

        
        all_hits = direct_hits + neighbor_hits
        ranked = self.reranker.rerank(all_hits, query, qtype=qtype)

        
        context = assemble_context(
            ranked, self.page_meta,
            max_tokens=self.config.context.max_tokens,
            max_graph_chars=self.config.context.max_graph_chars,
        )

        return RetrievalResult(
            hits=ranked,
            context=context,
            question_type=qtype,
            direct_count=len(direct_hits),
            graph_count=len(neighbor_hits),
            fallback=False,
        )

    def _vector_retrieve(self, variants: list[str], qtype: str = "fact") -> list[ScoredChunk]:
        
        all_hits: dict[str, ScoredChunk] = {}

        for variant in variants:
            q_emb = self.embedder.encode(variant)
            try:
                results = self.chroma.query(
                    query_embeddings=[q_emb.tolist()],
                    n_results=self.config.retrieval.top_k,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception:
                continue

            if not results or not results.get("ids") or not results["ids"][0]:
                continue

            for j, doc_id in enumerate(results["ids"][0]):
                # ChromaDB cosine distance → similarity
                distance = results["distances"][0][j]
                score = 1.0 - distance

                if score < self.config.retrieval.score_threshold:
                    continue

                metadata = results["metadatas"][0][j]
                text = results["documents"][0][j]
                page_id = metadata.get("page_id", "")

                
                if metadata.get("has_table"):
                    score *= self.config.retrieval.table_bonus

                
                if qtype == "diagnostic" and metadata.get("page_type") == "diagnostic":
                    score *= 1.15

                
                
                bias = self.config.retrieval.type_bias.get(qtype, {}).get(
                    metadata.get("page_type", ""), 1.0)
                if bias != 1.0:
                    score *= bias

                
                if page_id not in all_hits or score > all_hits[page_id].score:
                    all_hits[page_id] = ScoredChunk(
                        chunk_id=doc_id,
                        page_id=page_id,
                        score=score,
                        metadata=metadata,
                        text=text,
                    )

        
        hits = sorted(all_hits.values(), key=lambda h: h.score, reverse=True)
        return hits[:self.config.retrieval.top_k]

    def _bm25_retrieve(self, query: str) -> list[ScoredChunk]:
        
        return bm25_retrieve(query, self._bm25_data, self._bm25,
                             top_k=self.config.retrieval.top_k)

    def _sections_around(self, meta: dict, chunk_meta: dict,
                         window: int) -> str:
        
        sections = meta.get("sections", [])
        if not sections:
            return ""
        idx = chunk_meta.get("section_index", 0)
        title = chunk_meta.get("section_title", "")
        if title:
            for i, s in enumerate(sections):
                if s.get("title") == title:
                    idx = i
                    break
        idx = max(0, min(idx, len(sections) - 1))
        start = max(0, idx - window)
        end = min(len(sections), idx + window + 1)
        return "\n\n".join(
            f"## {s['title']}\n{s['content']}" for s in sections[start:end]
        )

    def _expand_small_to_large(self, chunks: list[ScoredChunk]) -> list[ExpandedHit]:
        
        expanded = []
        seen = set()

        for chunk in chunks:
            pid = chunk.page_id
            if pid in seen:
                continue
            seen.add(pid)

            meta = self.page_meta.get(pid, {})
            if not meta:
                continue

            ptype = meta.get("type", "raw")

            
            
            if ptype in LIGHT_TYPES:
                full_text = meta.get("full_text", chunk.text)
                if len(full_text) > self.config.index.max_light_page_chars:
                    context = self._sections_around(
                        meta, chunk.metadata, window=2) or full_text
                else:
                    context = full_text
            
            elif ptype in HEAVY_TYPES:
                context = self._sections_around(
                    meta, chunk.metadata, window=1) or chunk.text
            else:
                context = chunk.text

            hit_sections = [chunk.metadata.get("section_title", "")]
            source_papers = meta.get("source_papers", [])

            expanded.append(ExpandedHit(
                page_id=pid,
                score=chunk.score,
                context_text=context,
                context_size=len(context),
                page_type=ptype,
                is_direct_hit=True,
                hit_sections=hit_sections,
                source_papers=source_papers,
                metadata=chunk.metadata,
                chunk_text=chunk.text,
                updated=meta.get("updated", ""),
            ))

        return expanded

    def _graph_expand(self, direct_hits: list[ExpandedHit],
                      query: str) -> list[ExpandedHit]:
        
        seen_pages = {h.page_id for h in direct_hits}

        
        
        candidates = set()
        in_counts: dict[str, int] = defaultdict(int)
        causal_floor: dict[str, float] = {}
        for hit in direct_hits:
            for nb in self.graph.get_neighbors(hit.page_id):
                if nb not in seen_pages:
                    candidates.add(nb)
            if self.config.graph.expand_in_links:
                for nb in self.graph.get_in_neighbors(hit.page_id):
                    if nb not in seen_pages:
                        in_counts[nb] += 1
            for nb, _label, weight in self.causal_graph.neighbors(hit.page_id):
                if nb not in seen_pages:
                    candidates.add(nb)
                    causal_floor[nb] = max(causal_floor.get(nb, 0.0), weight)

        if not candidates and not in_counts:
            return []

        
        
        max_cand = self.config.graph.max_candidates
        if self.config.graph.expand_in_links and in_counts:
            in_list = [nb for nb, _ in sorted(
                in_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
            out_list = sorted(candidates)[:max_cand * 3 // 4]
            candidate_list = (out_list + in_list)[:max_cand]
        else:
            candidate_list = sorted(candidates)[:max_cand]

        
        query_emb = self.embedder.encode(query)

        if not candidate_list:
            return []

        candidate_set = set(candidate_list)
        try:
            results = self.chroma.query(
                query_embeddings=[query_emb.tolist()],
                n_results=min(len(candidate_list) * 3, 50),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []

        if not results or not results.get("ids") or not results["ids"][0]:
            return []

        
        
        
        best_per_page = {}
        for j, doc_id in enumerate(results["ids"][0]):
            score = 1.0 - results["distances"][0][j]
            metadata = results["metadatas"][0][j]
            pid = metadata.get("page_id", "")
            if pid not in candidate_set:
                continue
            if pid in causal_floor:
                score = max(score, 0.55 + 0.1 * min(causal_floor[pid], 2.0))
            if score < self.config.graph.neighbor_score_threshold:
                continue
            if pid not in best_per_page or score > best_per_page[pid]["score"]:
                best_per_page[pid] = {
                    "score": score,
                    "doc": results["documents"][0][j],
                    "metadata": metadata,
                }

        neighbor_hits = []
        for cid, best in best_per_page.items():
            meta = self.page_meta.get(cid, {})
            ptype = meta.get("type", "")

            if ptype in HEAVY_TYPES:
                ctx = self._sections_around(
                    meta, best["metadata"], window=1) or best["doc"]
            else:
                ctx = best["doc"]

            source_papers = meta.get("source_papers", [])
            neighbor_hits.append(ExpandedHit(
                page_id=cid,
                score=best["score"],
                context_text=ctx,
                context_size=len(ctx),
                page_type=ptype,
                is_direct_hit=False,
                is_causal=cid in causal_floor,
                hit_sections=[best["metadata"].get("section_title", "")],
                source_papers=source_papers,
                metadata=best["metadata"],
                chunk_text=best["doc"],
                updated=meta.get("updated", ""),
            ))

        
        neighbor_hits.sort(key=lambda h: h.score, reverse=True)

        result = []
        total_chars = 0
        for nh in neighbor_hits[:self.config.graph.max_expanded]:
            if total_chars + nh.context_size > self.config.context.max_graph_chars:
                break
            total_chars += nh.context_size
            result.append(nh)

        return result
