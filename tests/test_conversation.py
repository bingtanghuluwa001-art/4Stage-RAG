"""Tests for ConversationManager."""

import pytest

from src.utils import Config, estimate_tokens
from src.conversation import ConversationManager


@pytest.fixture
def mgr():
    return ConversationManager(Config())  


class TestTokenBudget:

    def test_overlong_history_trimmed_to_budget(self, mgr):
        
        sid = mgr.get_or_create_session().session_id
        mgr.add_turn(sid, "问题", "很长的回答" * 2000)  

        history = mgr.build_chat_history(sid)

        total = sum(estimate_tokens(m["content"]) for m in history)
        assert total <= mgr.max_history_tokens
        
        assert len(history) >= 2

    def test_trimming_does_not_mutate_stored_history(self, mgr):
        
        sid = mgr.get_or_create_session().session_id
        long_answer = "很长的回答" * 2000
        mgr.add_turn(sid, "问题", long_answer)

        mgr.build_chat_history(sid)

        state = mgr.sessions[sid]
        assert state.history[-1]["content"] == long_answer

    def test_short_history_untouched(self, mgr):
        
        sid = mgr.get_or_create_session().session_id
        mgr.add_turn(sid, "问题一", "回答一")
        mgr.add_turn(sid, "问题二", "回答二")

        history = mgr.build_chat_history(sid)

        assert len(history) == 4
        assert history[0]["content"] == "问题一"


class TestSummarize:

    def test_summary_covers_all_turns(self, mgr):
        
        turns = [
            {"role": "user", "content": "什么是高级醇"},
            {"role": "assistant", "content": "引用 [[concepts/高级醇]]，总量 1.85 g/L。"},
            {"role": "user", "content": "如何降低"},
            {"role": "assistant", "content": "引用 [[concepts/降杂提质]]，控温发酵 30℃。"},
        ]

        summary = mgr._summarize_turns(turns)

        assert "concepts/高级醇" in summary       
        assert "concepts/降杂提质" in summary     
        assert "1.85 g/L" in summary
        assert "30℃" in summary

    def test_summary_limits_size(self, mgr):
        
        turns = []
        for i in range(20):
            turns.append({"role": "user", "content": f"问题{i}"})
            turns.append({"role": "assistant",
                          "content": f"引用 [[页面{i}]]，数值 {i}℃。"})

        summary = mgr._summarize_turns(turns)

        assert len(summary) < 2000
