"""Unit tests for QaEngine pure functions."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.qa_engine import QaEngine, _compute_confidence_fallback
from src.reranker import RetrievalResult
from src.utils import Config


class _FakeRetrieval:
    def __init__(self, direct=0, graph=0, fallback=False):
        self.direct_count = direct
        self.graph_count = graph
        self.fallback = fallback




def test_fallback_level_high():
    r = _FakeRetrieval(direct=3)
    ans = "内容 — [[concepts/高级醇]] [引用]。"
    level, evidence = _compute_confidence_fallback(r, ans)
    assert level == "高"
    assert "直接命中 3 页" in evidence


def test_fallback_level_mid_with_infer():
    r = _FakeRetrieval(direct=2)
    ans = "内容 — [推演] 依据：A 页说 X。"
    level, _ = _compute_confidence_fallback(r, ans)
    assert level == "中"


def test_fallback_level_mid_with_gap():
    r = _FakeRetrieval(direct=2)
    ans = "内容 — [[concepts/x]] [引用]。\n知识缺口：未覆盖 XX。"
    level, evidence = _compute_confidence_fallback(r, ans)
    assert level == "中"
    assert "知识缺口：有" in evidence


def test_fallback_level_mid_graph_dominant():
    r = _FakeRetrieval(direct=1, graph=4)
    ans = "内容 — [[diagnostics/01-x]] [引用]。"
    level, _ = _compute_confidence_fallback(r, ans)
    assert level == "中"


def test_fallback_level_low_with_guess():
    r = _FakeRetrieval(direct=3)
    ans = "内容 — [推测] 知识库无直接数据。"
    level, _ = _compute_confidence_fallback(r, ans)
    assert level == "低"


def test_fallback_none_without_hits():
    r = _FakeRetrieval(direct=0, graph=0)
    level, evidence = _compute_confidence_fallback(r, "内容 [引用]。")
    assert level is None
    assert evidence is None




class _FakeHit:
    def __init__(self, pid):
        self.page_id = pid


def _make_engine(judge_value=None, monkeypatch=None, judge_raises=False):
    e = QaEngine.__new__(QaEngine)
    e.config = Config()  
    if judge_raises:
        def _boom(q, c):
            raise RuntimeError("裁决调用失败")
        monkeypatch.setattr(e, "_judge_coverage", _boom)
    else:
        monkeypatch.setattr(e, "_judge_coverage", lambda q, c: judge_value)
    return e


def test_override_releases_in_domain(monkeypatch):
    e = _make_engine(True, monkeypatch)
    r = RetrievalResult(fallback=True, fallback_reason="below_reject_threshold",
                        fallback_candidates=[_FakeHit("concepts/x")],
                        fallback_context="ctx")
    e._maybe_override_fallback("查询", r)
    assert r.fallback is False
    assert len(r.hits) == 1
    assert r.context == "ctx"
    assert r.low_confidence is True


def test_override_keeps_refusal_out_of_domain(monkeypatch):
    e = _make_engine(False, monkeypatch)
    r = RetrievalResult(fallback=True, fallback_reason="below_reject_threshold",
                        fallback_candidates=[_FakeHit("concepts/x")])
    e._maybe_override_fallback("查询", r)
    assert r.fallback is True
    assert len(r.hits) == 0


def test_override_skips_data_questions(monkeypatch):
    e = _make_engine(True, monkeypatch)
    r = RetrievalResult(fallback=True, question_type="data",
                        fallback_candidates=[_FakeHit("x")])
    e._maybe_override_fallback("2025年1月KPI多少", r)
    assert r.fallback is True


def test_override_no_candidates_keeps_refusal(monkeypatch):
    e = _make_engine(True, monkeypatch)
    r = RetrievalResult(fallback=True, fallback_reason="no_results")
    e._maybe_override_fallback("查询", r)
    assert r.fallback is True


def test_override_judge_exception_keeps_refusal(monkeypatch):
    e = _make_engine(True, monkeypatch, judge_raises=True)
    r = RetrievalResult(fallback=True, fallback_reason="below_reject_threshold",
                        fallback_candidates=[_FakeHit("x")])
    e._maybe_override_fallback("查询", r)
    assert r.fallback is True


def test_override_noop_when_not_fallback(monkeypatch):
    e = _make_engine(False, monkeypatch)
    r = RetrievalResult(hits=[_FakeHit("concepts/x")], context="c")
    e._maybe_override_fallback("查询", r)
    assert r.fallback is False
    assert len(r.hits) == 1
    assert r.low_confidence is False
