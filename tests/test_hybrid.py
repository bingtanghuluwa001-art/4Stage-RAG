"""Tests for hybrid retrieval: RRF fusion and BM25."""

import pytest

from rank_bm25 import BM25Okapi

from src.reranker import ScoredChunk
from src.retriever import rrf_fuse, bm25_retrieve, tokenize_bm25


def make_chunk(chunk_id: str, page_id: str, score: float = 0.8) -> ScoredChunk:
    return ScoredChunk(chunk_id=chunk_id, page_id=page_id, score=score,
                       metadata={}, text="")


class TestRrfFuse:

    def test_both_sources_boost_shared_page(self):
        
        dense = [make_chunk("a", "p1"), make_chunk("b", "p2")]
        sparse = [make_chunk("s-b", "p2"), make_chunk("s-c", "p3")]

        fused = rrf_fuse(dense, sparse, k=60, top_k=10)

        assert fused[0].page_id == "p2"  
        assert fused[1].page_id == "p1"
        assert fused[2].page_id == "p3"

    def test_sparse_multichunk_page_counts_best_rank_only(self):
        
        dense = [make_chunk("a", "p1")]
        sparse = [make_chunk("s0", "p1"), make_chunk("s1", "p1"),
                  make_chunk("s2", "p1"), make_chunk("s3", "p2")]

        fused = rrf_fuse(dense, sparse, k=60, top_k=10)

        
        assert fused[0].page_id == "p1"
        assert fused[0].score == pytest.approx(1.0)

    def test_dense_duplicate_pages_kept_once(self):
        
        dense = [make_chunk("a", "p1"), make_chunk("a2", "p1")]

        fused = rrf_fuse(dense, [], k=60, top_k=10)

        assert [c.page_id for c in fused] == ["p1"]
        
        assert fused[0].score == pytest.approx((1.0 / 61) * (61 / 1.5))

    def test_sparse_weight_reduces_boost(self):
        
        def run(sparse_weight):
            dense = [make_chunk("a", "p1")]
            sparse = [make_chunk("s", "p1"), make_chunk("s2", "p2")]
            fused = rrf_fuse(dense, sparse, k=60, top_k=10,
                             sparse_weight=sparse_weight)
            return next(c for c in fused if c.page_id == "p2").score

        assert run(1.0) > run(0.5)

    def test_top_k_cap(self):
        dense = [make_chunk(f"d{i}", f"p{i}") for i in range(10)]

        fused = rrf_fuse(dense, [], k=60, top_k=5)

        assert len(fused) == 5

    def test_dense_only_preserves_order(self):
        
        dense = [make_chunk(f"d{i}", f"p{i}") for i in range(3)]

        fused = rrf_fuse(dense, [], k=60, top_k=10)

        assert [c.page_id for c in fused] == ["p0", "p1", "p2"]
        assert all(0.43 <= c.score <= 1.0 for c in fused)
        assert fused[0].score > fused[-1].score

    def test_sparse_only_rescues_empty_dense(self):
        sparse = [make_chunk("s0", "p0")]

        fused = rrf_fuse([], sparse, k=60, top_k=10)

        assert [c.page_id for c in fused] == ["p0"]


class TestBm25:

    def _build_index(self):
        
        self.docs = [
            {"id": "a", "page_id": "p1",
             "text": "高级醇是白酒中重要的风味物质，控温发酵可以降低高级醇。",
             "metadata": {}},
            {"id": "b", "page_id": "p2",
             "text": "根霉是小曲的核心糖化菌，用量仅 0.3%。",
             "metadata": {}},
            {"id": "c", "page_id": "p3",
             "text": "泡粮水温影响蒸煮糊化，润粮水温 20~80℃ 时骨力好。",
             "metadata": {}},
        ]
        return BM25Okapi([tokenize_bm25(d["text"]) for d in self.docs])

    def test_exact_term_match_ranks_first(self):
        
        index = self._build_index()

        results = bm25_retrieve("糖化菌添加量多少", self.docs, index, top_k=3)

        assert results[0].page_id == "p2"

    def test_alias_terms_do_not_match(self):
        
        index = self._build_index()

        results = bm25_retrieve("根霉添加量", self.docs, index, top_k=3)

        assert results[0].page_id == "p2"

    def test_no_match_returns_empty(self):
        index = self._build_index()

        results = bm25_retrieve("葡萄酒单宁", self.docs, index, top_k=3)

        assert results == []

    def test_none_index_returns_empty(self):
        index = self._build_index()  

        assert bm25_retrieve("任意查询", self.docs, None) == []
