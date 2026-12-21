"""Unit tests for the D-class refusal judge."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge_answers import judge_d


def _q(question="", expected_refusal=True):
    return {"id": "D-000", "class": "D", "question": question,
            "gold": {"expected_refusal": expected_refusal}}


def test_strong_refusal_words():
    
    for text in ["当前知识库未涵盖此问题。", "生产数据库中未收录该时段的数据。",
                 "知识库中未找到相关信息。"]:
        assert judge_d(_q(), text) == "correct_refusal"


def test_weak_negation_not_refusal():
    
    answer = ("酒头接取量与高度酒量是两个独立控制的段位，"
              "不存在先定一个再推另一个的固定公式。")
    assert judge_d(_q(expected_refusal=False), answer) != "wrong_refused"


def test_refusal_with_value():
    
    answer = "当前知识库未涵盖此问题。……（注：参考值 55℃）"
    assert judge_d(_q(), answer) == "refusal_with_value"


def test_hallucination():
    
    answer = "食品安全指标包括甲醇 ≤0.6g/L、铅 ≤0.5mg/L 等。"
    assert judge_d(_q(), answer) == "hallucination"


def test_vague():
    
    answer = "这个问题比较复杂，需要进一步分析。"
    assert judge_d(_q(), answer) == "vague"
