"""Tests for DashScopeEmbedder cache (mock API)."""

import numpy as np
import pytest

from src.embedder import DashScopeEmbedder


class FakeEmbedder(DashScopeEmbedder):
    

    def __init__(self, *args, **kwargs):
        self.api_calls = []
        super().__init__(*args, **kwargs)

    def _call_api(self, texts, text_type="document"):
        self.api_calls.append((tuple(texts), text_type))
        return [[0.1] * self.dimension_val for _ in texts]


@pytest.fixture
def emb():
    return FakeEmbedder(api_key="fake", cache_path="")


class TestEmbeddingCache:

    def test_encode_caches_repeat_queries(self, emb):
        
        v1 = emb.encode("如何降低高级醇")
        v2 = emb.encode("如何降低高级醇")

        assert v1 is v2  
        assert len(emb.api_calls) == 1
        assert emb.cache_size == 1

    def test_cache_key_distinguishes_text_type(self, emb):
        
        emb.encode("高级醇")
        emb.encode_batch(["高级醇"])

        assert emb.cache_size == 2
        assert len(emb.api_calls) == 2

    def test_encode_batch_partial_hits(self, emb):
        
        emb.encode_batch(["文档A", "文档B"])
        n_after_first = len(emb.api_calls)

        out = emb.encode_batch(["文档A", "文档B", "文档C"])

        assert len(out) == 3
        assert len(emb.api_calls) == n_after_first + 1  
        assert emb.cache_size == 3

    def test_persistent_cache_roundtrip(self, tmp_path):
        
        path = str(tmp_path / "cache.pkl")
        e1 = FakeEmbedder(api_key="fake", cache_path=path)
        e1.encode("持久化查询")
        e1.flush_cache()

        e2 = FakeEmbedder(api_key="fake", cache_path=path)
        assert e2.cache_size == 1
        e2.encode("持久化查询")
        assert len(e2.api_calls) == 0  
