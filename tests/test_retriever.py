"""Tests for HybridRetriever Small-to-Large expansion logic."""

import pytest

from src.utils import Config
from src.retriever import HybridRetriever
from src.reranker import ScoredChunk, Reranker


@pytest.fixture
def retriever():
    
    r = HybridRetriever.__new__(HybridRetriever)
    r.config = Config()  
    r.config.rerank.strategy = "heuristic"  
    r.page_meta = {}
    r.synonym_map = {}
    r.reranker = Reranker(r.config)
    r._bm25 = None  
    r._term_df = {}   
    r._n_chunks = 0
    return r


def make_meta(char_counts: list[int]) -> dict:
    
    sections = [
        {"title": f"节{i}", "content": f"S{i}内容" + "字" * n,
         "char_count": n, "has_table": False}
        for i, n in enumerate(char_counts)
    ]
    full_text = "\n\n".join(f"## {s['title']}\n{s['content']}" for s in sections)
    return {"type": "concept", "sections": sections, "full_text": full_text}


def make_chunk(section_index: int, section_title: str) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"concepts/x__{section_index}",
        page_id="concepts/x",
        score=0.9,
        metadata={"section_index": section_index,
                  "section_title": section_title},
    )


class TestSmallToLarge:

    def test_light_page_returns_full_text(self, retriever):
        
        meta = make_meta([200, 300, 400])
        retriever.page_meta["concepts/x"] = meta
        chunk = make_chunk(1, "节1")

        hits = retriever._expand_small_to_large([chunk])

        assert len(hits) == 1
        assert hits[0].context_text == meta["full_text"]

    def test_oversized_light_page_degrades_to_neighbors(self, retriever):
        
        meta = make_meta([800] * 8)  
        retriever.page_meta["concepts/x"] = meta
        assert len(meta["full_text"]) > retriever.config.index.max_light_page_chars
        chunk = make_chunk(4, "节4")

        hits = retriever._expand_small_to_large([chunk])

        ctx = hits[0].context_text
        
        assert "## 节4" in ctx          
        assert "## 节2" in ctx and "## 节6" in ctx
        assert "## 节0" not in ctx and "## 节7" not in ctx
        assert ctx != meta["full_text"]

    def test_neighbor_window_uses_title_match(self, retriever):
        
        meta = make_meta([800] * 8)
        retriever.page_meta["concepts/x"] = meta
        
        chunk = make_chunk(0, "节4")

        hits = retriever._expand_small_to_large([chunk])

        ctx = hits[0].context_text
        assert "## 节4" in ctx
        assert "## 节2" in ctx and "## 节6" in ctx
        assert "## 节0" not in ctx

    def test_heavy_page_returns_plus_minus_one(self, retriever):
        
        meta = make_meta([800] * 4)
        meta["type"] = "source-summary"
        retriever.page_meta["concepts/x"] = meta
        chunk = make_chunk(1, "节1")

        hits = retriever._expand_small_to_large([chunk])

        ctx = hits[0].context_text
        assert "## 节0" in ctx and "## 节1" in ctx and "## 节2" in ctx
        assert "## 节3" not in ctx

    def test_missing_sections_falls_back_to_full_text(self, retriever):
        
        meta = {"type": "concept", "sections": [],
                "full_text": "整页文本" * 1100}  
        retriever.page_meta["concepts/x"] = meta
        chunk = make_chunk(0, "节0")

        hits = retriever._expand_small_to_large([chunk])

        assert hits[0].context_text == meta["full_text"]


class TestRejectThreshold:
    

    def test_below_threshold_rejects(self, retriever):
        retriever.config.retrieval.reject_threshold = 0.68
        retriever._vector_retrieve = lambda variants, qtype="fact": [
            ScoredChunk(chunk_id="c1", page_id="concepts/a", score=0.60,
                        metadata={}, text="t"),
        ]

        result = retriever.retrieve("葡萄酒的单宁含量如何影响口感？")

        assert result.fallback is True
        assert result.fallback_reason == "below_reject_threshold"
        assert result.hits == []

    def test_above_threshold_proceeds(self, retriever):
        
        retriever.config.retrieval.reject_threshold = 0.68
        retriever._vector_retrieve = lambda variants, qtype="fact": [
            ScoredChunk(chunk_id="c1", page_id="concepts/a", score=0.72,
                        metadata={}, text="t"),
        ]

        result = retriever.retrieve("测试查询")

        
        
        assert result.fallback_reason != "below_reject_threshold"


class TestClassifyQuestion:
    

    def test_data_query_with_time_and_metric(self):
        from src.retriever import classify_question
        
        assert classify_question("3月份优级率是多少") == "data"
        assert classify_question("2025年出酒率数据") == "data"
        assert classify_question("5号窖池的入池温度多少") == "data"
        assert classify_question("这个批次水分情况怎么样") == "data"

    def test_prescriptive_question_is_knowledge_not_data(self):
        from src.retriever import classify_question
        
        assert classify_question("发酵温度多少度最合适") != "data"
        assert classify_question("入池温度的标准范围是多少") != "data"
        
        assert classify_question("出酒率是什么") == "what"

    def test_diagnostic_takes_priority_over_data(self):
        from src.retriever import classify_question
        
        assert classify_question("3月杂醇油超标怎么办") == "diagnostic"
        assert classify_question("这批酒为什么酸度偏高") == "diagnostic"

    def test_time_only_without_metric_is_not_data(self):
        from src.retriever import classify_question
        
        assert classify_question("12987工艺是什么") != "data"
        assert classify_question("1年生产周期的原理") != "data"
