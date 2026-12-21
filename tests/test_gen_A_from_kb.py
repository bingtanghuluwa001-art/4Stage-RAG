"""Unit tests for gen_A_from_kb parser functions."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.gen_A_from_kb import (_clean_statement, extract_range, filter_param_row,
                                parse_site_param_table, parse_parenthetical,
                                _principle_question)



def test_range():
    assert extract_range("60-85℃") == {"lo": 60.0, "hi": 85.0, "unit": "℃", "text": "60-85℃"}


def test_range_pct_both_sides():
    v = extract_range("65%-100%")
    assert v["lo"] == 65.0 and v["hi"] == 100.0 and v["unit"] == "%"


def test_plusminus():
    v = extract_range("0.5±0.2%")
    assert v["lo"] == 0.3 and v["hi"] == 0.7 and v["unit"] == "%"


def test_le():
    v = extract_range("≤3℃")
    assert v["lo"] is None and v["hi"] == 3.0 and v["unit"] == "℃"


def test_ge():
    v = extract_range("≥65%")
    assert v["lo"] == 65.0 and v["hi"] is None and v["unit"] == "%"


def test_single_value_with_unit():
    v = extract_range("150A")
    assert v["lo"] == 150.0 and v["hi"] == 150.0 and v["unit"] == "A"


def test_range_with_space_unit():
    v = extract_range("4-6 分钟")
    assert v["lo"] == 4.0 and v["hi"] == 6.0 and v["unit"] == "分钟"


def test_complex_unit():
    v = extract_range("0.03-0.07MPa")
    assert v["unit"] == "MPa"
    v = extract_range("0.5-5.0g/100g")
    assert v["unit"] == "g/100g"


def test_no_number_returns_none():
    assert extract_range("柔熟透心") is None




def test_cond_split():
    main, conds = parse_parenthetical("60-85℃（示例条件 70-80℃）")
    assert main == "60-85℃"
    assert conds[0]["cond"] == "示例条件 70-80℃"


def test_nested_paren():
    main, conds = parse_parenthetical("3-5 个（目标 4-4.5）")
    assert main == "3-5 个"
    assert "目标" in conds[0]["cond"]


def test_no_paren():
    main, conds = parse_parenthetical("≤3℃")
    assert main == "≤3℃" and conds == []




TBL = """| 参数 | 标准值 | 来源 |
|------|--------|------|
| 泡粮水温 | 60-85℃（示例条件 70-80℃） | STD-101 B/4 |
| 浸泡时间 | 14±4h（16-20h 为佳） | 工艺标准 |
| 初蒸保压 | 0.03-0.07MPa, 10-60min | STD-101 B/4 |
| 排水压力/时间 | 0.08-0.12MPa, 8-13min | STD-102 |
| 熟粮感官 | 柔熟透心 | STD-102 |
| 粮壳打捞标准 | 单桶最大成片≤15粒，成片数≤4处 | STD-103 |"""


def test_parse_table_basic():
    rows = parse_site_param_table("site/01-泡粮工序", TBL)
    params = [r["param"] for r in rows]
    assert "泡粮水温" in params
    assert "排水压力" in params and "排水时间" in params  
    assert "初蒸保压" in params
    assert "熟粮感官" not in params   


def test_parse_table_values():
    rows = parse_site_param_table("site/01-泡粮工序", TBL)
    by = {r["param"]: r for r in rows}
    assert by["浸泡时间"]["values"][0]["lo"] == 10.0   # 16±6h → 10-22h
    assert by["浸泡时间"]["values"][0]["hi"] == 18.0
    assert by["泡粮水温"]["conds"][0]["cond"] == "示例条件 70-80℃"
    assert by["初蒸保压"]["dual"] is True


# ── filter_param_row：gate ──

def test_filter_fuzzy():
    row = {"param": "粮壳打捞标准", "main": "单桶最大成片≤15粒，成片数≤4处",
           "values": [{"lo": None, "hi": 15}], "dual": False}
    assert filter_param_row(row) == "fuzzy"


def test_filter_pass():
    row = {"param": "浸泡时间", "main": "14±4h",
           "values": [{"lo": 10.0, "hi": 18.0}], "dual": False}
    assert filter_param_row(row) is None




def test_clean_statement():
    s = "> **核心微生物群** = 功能微生物群\n\n冗余分析\n"
    assert "**" not in _clean_statement(s)


def test_clean_statement_strips_wikilink():
    s = "酒曲试产控制→[[10.wiki/site/04-糖化培菌工序]]。"
    t = _clean_statement(s)
    assert "[[" not in t and "]]" not in t




def test_principle_question_question_word():
    assert _principle_question("生态洞酿", "为什么洞酿") == "为什么洞酿？"


def test_principle_question_fragment():
    assert _principle_question("发酵槽车", "与乙乳比调控的关联") == "发酵槽车乙乳比调控的关联是什么？"


def test_principle_question_generic():
    assert _principle_question("产酯酵母", "生产实践") == "产酯酵母的生产实践是什么？"
