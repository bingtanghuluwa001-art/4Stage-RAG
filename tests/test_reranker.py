"""Tests for Reranker heuristic bonuses."""

from datetime import datetime, timedelta

import pytest

from src.utils import Config
from src.reranker import ExpandedHit, Reranker


@pytest.fixture
def reranker():
    config = Config()
    config.rerank.strategy = "heuristic"  
    return Reranker(config)


def make_hit(updated: str = "", score: float = 0.8) -> ExpandedHit:
    return ExpandedHit(
        page_id="concepts/测试页",
        score=score,
        context_text="测试上下文",
        page_type="concept",
        metadata={"has_table": False},
        updated=updated,
    )


class TestRecencyBonus:

    def test_recent_page_gets_full_bonus(self, reranker):
        today = datetime.now().strftime("%Y-%m-%d")
        assert reranker._recency_bonus(today) == pytest.approx(
            reranker.recency_weight)

    def test_old_page_bonus_decays_to_zero(self, reranker):
        ancient = (datetime.now() - timedelta(days=3650)).strftime("%Y-%m-%d")
        assert reranker._recency_bonus(ancient) == 0.0

    def test_empty_or_invalid_date_returns_zero(self, reranker):
        assert reranker._recency_bonus("") == 0.0
        assert reranker._recency_bonus("not-a-date") == 0.0

    def test_recency_affects_final_ranking(self, reranker):
        
        recent = datetime.now().strftime("%Y-%m-%d")
        ancient = (datetime.now() - timedelta(days=3650)).strftime("%Y-%m-%d")
        old_hit = make_hit(updated=ancient)
        new_hit = make_hit(updated=recent)

        ranked = reranker.rerank([old_hit, new_hit])

        assert ranked[0].page_id == new_hit.page_id

    def test_recency_disabled_by_config(self):
        config = Config()
        config.rerank.strategy = "heuristic"
        config.rerank.recency_weight = 0.0
        reranker = Reranker(config)

        recent = datetime.now().strftime("%Y-%m-%d")
        old_hit = make_hit(updated="2020-01-01")
        new_hit = make_hit(updated=recent)

        
        ranked = reranker.rerank([old_hit, new_hit])
        assert ranked[0].page_id == old_hit.page_id
