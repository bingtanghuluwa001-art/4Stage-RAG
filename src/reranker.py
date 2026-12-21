"""Heuristic reranker with optional cross-encoder and context assembly."""

from dataclasses import dataclass, field


@dataclass
class ScoredChunk:
    
    chunk_id: str
    page_id: str
    score: float
    metadata: dict = field(default_factory=dict)
    text: str = ""


@dataclass
class ExpandedHit:
    
    page_id: str
    score: float = 0.0
    final_score: float = 0.0
    context_text: str = ""
    context_size: int = 0
    page_type: str = ""
    is_direct_hit: bool = True
    is_causal: bool = False   
    hit_sections: list = field(default_factory=list)
    source_papers: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    chunk_text: str = ""  
    updated: str = ""     


@dataclass
class RetrievalResult:
    
    hits: list[ExpandedHit] = field(default_factory=list)
    context: str = ""
    question_type: str = "fact"
    direct_count: int = 0
    graph_count: int = 0
    fallback: bool = False
    fallback_reason: str = ""
    
    fallback_candidates: list = field(default_factory=list)
    fallback_context: str = ""
    low_confidence: bool = False


class Reranker:
    

    def __init__(self, config, graph=None):
        self.config = config
        self.graph = graph  
        self.direct_hit_bonus = config.rerank.direct_hit_bonus
        self.table_bonus = config.rerank.table_bonus
        self.type_bonus = config.rerank.type_bonus
        self.pagerank_weight = getattr(config.rerank, 'pagerank_weight', 0.05)
        self.recency_weight = getattr(config.rerank, 'recency_weight', 0.05)
        self.recency_decay_days = getattr(config.rerank, 'recency_decay_days', 730)
        self.strategy = getattr(config.rerank, 'strategy', 'auto')
        self.ce_model_name = getattr(
            config.rerank, 'cross_encoder_model', 'BAAI/bge-reranker-v2-m3')
        self.ce_candidates = getattr(
            config.rerank, 'cross_encoder_candidates', 8)
        self.ce_max_chars = getattr(
            config.rerank, 'cross_encoder_max_chars', 800)
        self._ce_model = None          
        self._ce_load_failed = False   

    # ── Cross-Encoder ──

    def _ensure_cross_encoder(self) -> bool:
        
        if self._ce_model is not None:
            return True
        if self._ce_load_failed or self.strategy == "heuristic":
            return False
        try:
            import os as _os
            import torch as _torch
            _torch.set_num_threads(min(_os.cpu_count() or 4, 16))
            from sentence_transformers import CrossEncoder
            self._ce_model = CrossEncoder(self.ce_model_name, max_length=2048)
            return True
        except Exception as e:
            self._ce_load_failed = True
            print(f"[Reranker] CrossEncoder 加载失败，退回启发式重排: {e}")
            return False

    def warmup(self):
        
        if self.strategy != "heuristic":
            self._ensure_cross_encoder()

    def _recency_bonus(self, updated: str) -> float:
        
        if not updated:
            return 0.0
        try:
            from datetime import datetime
            d = datetime.strptime(updated[:10], "%Y-%m-%d")
            days = (datetime.now() - d).days
        except (ValueError, TypeError):
            return 0.0
        if days < 0 or days >= self.recency_decay_days:
            return 0.0
        return self.recency_weight * (1 - days / self.recency_decay_days)

    

    def rerank(self, hits: list[ExpandedHit], query: str = "",
               qtype: str = "fact") -> list[ExpandedHit]:
        
        causal_q = any(w in query for w in ("为什么", "为啥", "导致", "引起", "引发"))
        for h in hits:
            bonus = 0.0

            
            if h.is_direct_hit:
                bonus += self.direct_hit_bonus

            
            if h.is_causal and causal_q:
                bonus += 0.30

            
            bonus += self.type_bonus.get(h.page_type, 0.0)

            
            if h.metadata.get("has_table"):
                bonus += self.table_bonus

            
            if self.graph:
                pr = self.graph.get_pagerank(h.page_id)
                bonus += pr * self.pagerank_weight

            
            if self.recency_weight > 0:
                bonus += self._recency_bonus(h.updated)

            h.final_score = h.score + bonus

        ranked = sorted(hits, key=lambda h: h.final_score, reverse=True)

        
        
        
        
        if (self.strategy in ("cross_encoder", "auto")
                and qtype != "diagnostic" and query and ranked
                and self._ensure_cross_encoder()):
            try:
                from torch import nn
                candidates = ranked[:self.ce_candidates]
                pairs = [(query, h.chunk_text[:self.ce_max_chars] or h.context_text[:self.ce_max_chars])
                         for h in candidates]
                scores = self._ce_model.predict(
                    pairs, show_progress_bar=False,
                    activation_fn=nn.Sigmoid())
                for h, s in zip(candidates, scores):
                    h.final_score = float(s)
                ranked.sort(key=lambda h: h.final_score, reverse=True)
            except Exception as e:
                print(f"[Reranker] CrossEncoder 精排失败，保留启发式排序: {e}")

        return ranked


def assemble_context(hits: list[ExpandedHit], page_meta: dict,
                     max_tokens: int = 6000, max_graph_chars: int = 2000) -> str:
    
    
    direct = [h for h in hits if h.is_direct_hit]
    graph = [h for h in hits if not h.is_direct_hit]

    blocks = []
    total_chars = 0
    
    max_chars = max_tokens * 1.5

    
    for i, h in enumerate(direct, 1):
        block = _format_hit_block(h, i, is_direct=True)
        if total_chars + len(block) > max_chars:
            break
        blocks.append(block)
        total_chars += len(block)

    
    graph_chars = 0
    for i, h in enumerate(graph, len(direct) + 1):
        block = _format_hit_block(h, i, is_direct=False)
        if graph_chars + len(block) > max_graph_chars:
            break
        if total_chars + len(block) > max_chars:
            break
        blocks.append(block)
        total_chars += len(block)
        graph_chars += len(block)

    return "\n\n".join(blocks)


def _format_hit_block(hit: ExpandedHit, index: int, is_direct: bool = True) -> str:
    
    if is_direct:
        label = f"📌 来源 #{index} | 直接命中 | 相关度: {hit.final_score:.2f}"
        sep = "═" * 45
    else:
        label = f"🔗 来源 #{index} | 图谱关联 | 相关度: {hit.final_score:.2f}"
        sep = "─" * 45

    meta = hit.metadata
    tags = meta.get("tags", [])
    if isinstance(tags, list):
        tags_str = ", ".join(tags)
    else:
        tags_str = str(tags)

    source_papers = hit.source_papers or meta.get("source_papers", [])
    source_str = ""
    if source_papers:
        papers = source_papers[:3]
        source_str = "\n来源论文: " + ", ".join(f"[[{p}]]" for p in papers)

    hit_sections = hit.hit_sections or [meta.get("section_title", "")]
    sections_str = ", ".join(hit_sections)

    return f"""{sep}
{label}
页面: [[{hit.page_id}]]
类型: {hit.page_type} | 标签: {tags_str}
命中章节: {sections_str}{source_str}
{sep[:30]}
[以下内容来源: [[{hit.page_id}]]]
{hit.context_text}
{sep}"""
