"""Tests for GraphStore neighbors and PageRank cache."""

import pytest

from src.graph_store import GraphStore
from src.vault_parser import VaultParser


@pytest.fixture
def graph(mini_vault_dir):
    parser = VaultParser(mini_vault_dir)
    pages = parser.parse_all()
    g = GraphStore()
    g.build_from_pages(pages)
    return g


class TestNeighbors:

    def test_out_neighbors(self, graph):
        
        outs = graph.get_neighbors("concepts/高级醇")
        assert "concepts/发酵温度与酒质" in outs

    def test_in_neighbors(self, graph):
        
        ins = graph.get_in_neighbors("concepts/发酵温度与酒质")
        assert "concepts/高级醇" in ins
        assert "sources/发酵温度与酒质等级_示例2023" in ins

    def test_in_neighbors_unknown_page(self, graph):
        assert graph.get_in_neighbors("不存在的页面") == set()

    def test_pagerank_cached_after_build(self, graph):
        
        pr = graph.get_pagerank("concepts/高级醇")
        assert 0.0 <= pr <= 1.0
