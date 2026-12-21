"""Unit tests for the score_em scorer."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.score_em import score_em




def test_a_range_hit():
    gold = {"groups": [{"param": "浸泡时间",
                        "values": [{"lo": 8, "hi": 20, "unit": "h"}]}]}
    assert score_em("标准是 14±6h（8-20 小时）", gold)
    assert score_em("标准是 18h", gold)          
    assert score_em("标准是 19.5h", gold)        


def test_a_range_miss():
    gold = {"groups": [{"param": "浸泡时间",
                        "values": [{"lo": 8, "hi": 20, "unit": "h"}]}]}
    assert not score_em("标准是 30h", gold)
    assert not score_em("", gold)


def test_a_point_value():
    gold = {"groups": [{"param": "车间总运行电流上限",
                        "values": [{"lo": 150, "hi": 150, "unit": "A"}]}]}
    assert score_em("上限 150A", gold)
    assert score_em("上限 152A", gold)           
    assert not score_em("上限 154A", gold)


def test_a_one_sided():
    gold = {"groups": [{"param": "泡粮桶间温差",
                        "values": [{"lo": None, "hi": 3, "unit": "℃"}]}]}
    assert score_em("温差 ≤3℃", gold)
    assert score_em("温差 2.0℃", gold)
    assert not score_em("温差 3.2℃", gold)       


def test_a_units_mismatch():
    gold = {"groups": [{"param": "配糟酸度",
                        "values": [{"lo": 0.6, "hi": 1.4, "unit": "mmol"}]}]}
    assert not score_em("酸度 0.8g", gold)       


def test_a_multi_group_all_hit():
    gold = {"groups": [
        {"param": "泡粮桶间温差", "values": [{"lo": None, "hi": 3, "unit": "℃"}]},
        {"param": "箱床内各点温差", "values": [{"lo": None, "hi": 6, "unit": "℃"}]},
    ]}
    assert score_em("桶间温差 ≤3℃，箱床温差 ≤6℃", gold)
    assert not score_em("桶间温差 ≤3℃", gold)    




def test_b_expected():
    gold = {"expected": ["42.35"]}
    assert score_em("2025年5月优级率 42.35%", gold)
    
    assert not score_em("优级率 42.4%", gold)
    assert not score_em("优级率 43.5%", gold)
    assert score_em("优级率 42.35%", gold)


def test_b_expected_multi():
    gold = {"expected": ["41.20", "39.80"]}
    assert score_em("1月 41.20，2月 39.80", gold)
    assert not score_em("1月 41.20", gold)        


def test_empty_answer():
    assert not score_em("", {"expected": ["1"]})
    assert not score_em(None, {"expected": ["1"]})




def test_thousands_separator():
    
    gold = {"expected": ["2468"]}
    assert score_em("熟粮偏硬异常记录数 **2,468 条**", gold)


def test_plus_minus_expression():
    
    gold = {"groups": [{"param": "低温加曲比例",
                        "values": [{"lo": 0.3, "hi": 0.7, "unit": "%"}]}]}
    assert score_em("标准：干粮重的 0.5±0.2%（SOP）", gold)


def test_composite_unit_fallback():
    
    gold = {"groups": [{"param": "冷凝器常规清洗频次",
                        "values": [{"lo": 1, "hi": 3, "unit": "次/季度"}]}]}
    assert score_em("清洗频次标准：每季度 1-3 次", gold)
    assert score_em("清洗频次标准：1-3 次/季度", gold)


def test_du_unit_synonym():
    
    gold = {"groups": [{"param": "酒头返清酒度",
                        "values": [{"lo": 50, "hi": None, "unit": "度"}]}]}
    assert score_em("酒头返清酒度：50°以上（管道中）", gold)


def test_kg_per_l():
    
    gold = {"groups": [{"param": "加酸清洗触发流速",
                        "values": [{"lo": None, "hi": 3.5, "unit": "kg/L"}]}]}
    assert score_em("加酸清洗触发流速：≤3.5kg/L", gold)


def test_unknown_letter_unit_still_rejected():
    
    gold = {"groups": [{"param": "配糟酸度",
                        "values": [{"lo": 0.4, "hi": 1.2, "unit": "mmol"}]}]}
    assert not score_em("酸度 0.8g", gold)
