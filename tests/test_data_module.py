"""Tests for DataModule: build, template queries, NL2SQL validation, anchors, and engine branches."""

import csv
import json
import sqlite3

import pytest

from src.data_module import (DataModule, DataQueryResult, _sanitize_sql,
                             _parse_month)
from src.utils import DataModuleConfig
from src.reranker import RetrievalResult
from src.qa_engine import QaEngine, DATA_PROMPT


# ── fixtures ──

KPI_CSV = """月份,优级率,主体酒率,人均产量,成本控制率,吨酒耗粮,吨酒耗水,吨酒耗电,吨酒综合能耗,安全事故,污水达标
2025-04,41.20,,,,1.5,,,,0,100
2025-05,43.50,52.10,,,1.500,,,,0,100
"""

DETAIL_CSV = """生产批号,工序,异常开始时间,异常结束时间,原因分析,处理措施及结果跟踪,异常类型,登记人员,最后登记时间
BATCH-0001,05-发酵,2024-03-01,2024-04-10,检修停工，延长发酵,,,操作员甲,2024-04-12 07:30
BATCH-0002,02-蒸粮,2024-03-05 13:30,2024-03-20 14:30,示例设备故障,示例处置,设备,操作员乙,2024-04-12 07:30
RAW-0001,01-泡粮,2024-03-08,,水温偏高,,,操作员丙,2024-03-09 08:00
"""

STD_JSON = [
    {"batch": "BATCH-0001", "process": "05-发酵", "start": "2024-03-01",
     "entities": [{"process": "发酵", "type": "state", "name": "延长发酵", "pos": 6}]},
    {"batch": "BATCH-0002", "process": "02-蒸粮", "start": "2024-03-05",
     "entities": []},
]

FLAVOR_CSV = """序号,风味物质/指标,数值,单位,条件/场景,样品类型,来源论文,数据类型
1,高级醇,1.50,g/L,示例条件,小曲清香基酒,示例文献 2024,实测值
2,乙酸乙酯,2.0,g/L,常规工艺,小曲清香基酒,示例文献 2024,实测值
"""


@pytest.fixture
def mini_vault(tmp_path):
    (tmp_path / "kpi.csv").write_text(KPI_CSV, encoding="utf-8")
    (tmp_path / "detail.csv").write_text(DETAIL_CSV, encoding="utf-8")
    (tmp_path / "std.json").write_text(
        json.dumps(STD_JSON, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "flavor.csv").write_text(FLAVOR_CSV, encoding="utf-8")
    return tmp_path


@pytest.fixture
def module(mini_vault):
    cfg = DataModuleConfig(
        db_path=str(mini_vault / "baijiu_prod.db"),
        sources={
            "kpi_timeseries": "kpi.csv",
            "anomaly_detail": "detail.csv",
            "anomaly_std": "std.json",
            "flavor": "flavor.csv",
        },
    )
    m = DataModule(cfg, str(mini_vault))
    m.build()
    return m




def test_build_loads_core_tables(module, mini_vault):
    conn = sqlite3.connect(str(mini_vault / "baijiu_prod.db"))
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("kpi_monthly", "anomaly_events", "flavor_data")}
    conn.close()
    assert counts == {"kpi_monthly": 2, "anomaly_events": 3, "flavor_data": 2}


def test_build_std_join_marks_clean_status(module, mini_vault):
    conn = sqlite3.connect(str(mini_vault / "baijiu_prod.db"))
    rows = {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT batch_no, clean_status, symptom FROM anomaly_events").fetchall()}
    conn.close()
    assert rows["BATCH-0001"] == ("std_A", "延长发酵")
    assert rows["BATCH-0002"][0] == "std_A"
    assert rows["RAW-0001"][0] == "raw"


def test_build_missing_sources_skip(mini_vault):
    cfg = DataModuleConfig(db_path=str(mini_vault / "empty.db"), sources={})
    m = DataModule(cfg, str(mini_vault))
    stats = m.build()
    assert stats["kpi_monthly"] == 0 and stats["anomaly_events"] == 0
    assert stats["std_thresholds"] == 0  




def test_template_kpi_exact_month(module):
    r = module.query_data("2025年5月优级率是多少")
    assert r.matched and r.table == "kpi_monthly" and r.source == "template"
    assert len(r.rows) == 1 and r.rows[0]["month"] == "2025-05"
    assert r.rows[0]["yl_rate"] == 43.50


def test_template_kpi_bare_month_honest_empty(module):
    
    r = module.query_data("3月份优级率是多少")
    assert not r.matched and r.table == "kpi_monthly"


def test_template_kpi_year(module):
    r = module.query_data("2025年安全事故有几起")
    assert r.matched and len(r.rows) == 2  


def test_template_kpi_trend(module):
    r = module.query_data("今年优级率情况怎么样")
    assert r.matched and len(r.rows) == 2
    assert "order by month" in r.sql.lower()


def test_template_anomaly_aggregate(module):
    r = module.query_data("蒸粮异常有多少次")
    assert r.matched and r.table == "anomaly_events"
    assert r.rows[0]["process"] == "02-蒸粮" and r.rows[0]["cnt"] == 1


def test_template_flavor(module):
    r = module.query_data("高级醇的数值是多少")
    assert r.matched and r.table == "flavor_data"
    assert r.rows[0]["metric"] == "高级醇" and r.rows[0]["value"] == 1.50




def test_nl2sql_fallback(module):
    def fake_generator(schema_text, question):
        assert "kpi_monthly" in schema_text and "月度KPI" in schema_text
        return "SELECT * FROM kpi_monthly WHERE month >= '2025-05'"
    r = module.query_data("原料成本变化", sql_generator=fake_generator)
    assert r.matched and r.source == "nl2sql" and len(r.rows) == 1


def test_nl2sql_trailing_semicolon_ok(module):
    
    r = module.query_data("原料成本变化", sql_generator=lambda s, q:
                          "SELECT * FROM kpi_monthly WHERE month = '2025-05';")
    assert r.matched and len(r.rows) == 1
    assert ";" not in r.sql


def test_nl2sql_generator_failure(module):
    def bad_generator(schema_text, question):
        raise RuntimeError("boom")
    r = module.query_data("原料成本变化", sql_generator=bad_generator)
    assert not r.matched and "boom" in r.error




@pytest.mark.parametrize("sql", [
    "UPDATE kpi_monthly SET yl_rate = 1",
    "DROP TABLE kpi_monthly",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM kpi_monthly; DROP TABLE kpi_monthly",
    "SELECT * FROM kpi_monthly -- 注释",
    "SELECT * FROM kpi_monthly UNION SELECT * FROM flavor_data",
    "ATTACH DATABASE 'x.db' AS x",
    "",
])
def test_sanitize_rejects(sql):
    ok, reason = _sanitize_sql(sql, {"kpi_monthly", "flavor_data"})
    assert not ok, (sql, reason)


def test_sanitize_accepts_valid():
    ok, _ = _sanitize_sql(
        "SELECT month, yl_rate FROM kpi_monthly WHERE month = '2025-05'",
        {"kpi_monthly"})
    assert ok




def test_format_block_anchor(module):
    r = module.query_data("2025年5月优级率是多少")
    block = module.format_block(r)
    assert "[数据表: kpi_monthly | 2025-05]" in block
    assert "43.5" in block
    assert "SQLite" in block


def test_format_block_anchor_falls_back_to_row_number(module):
    
    r = module.query_data("原料成本变化", sql_generator=lambda s, q:
                          "SELECT anomaly_type FROM anomaly_events WHERE process LIKE '%泡粮%'")
    block = module.format_block(r)
    assert "[数据表: anomaly_events | #1]" in block
    assert "?" not in block




def test_parse_month():
    assert _parse_month("2025年5月优级率") == ("2025-05", "exact", None)
    assert _parse_month("2025-05 数据") == ("2025-05", "exact", None)
    assert _parse_month("3月份") == ("-03", "month_only", None)
    assert _parse_month("2025年") == ("2025", "year_only", None)
    assert _parse_month("12987工艺是什么") == (None, None, None)




STD_THRESHOLDS_CSV = """工序,参数名,标准值下限,标准值上限,单位,适用条件,检测时机/频次,std_no,clause,page_ref,备注
泡粮,泡粮水温,,,℃,,按示例频次检查,STD-001,4.3,[[10.wiki/site/01-泡粮工序]],检查频率类
蒸粮,初蒸压力,0.11,0.22,MPa,,示例阶段,STD-002,4.5,[[10.wiki/site/02-蒸粮工序]],
"""

STD_ADJUST_CSV = """工序,异常类型,异常事项,解决措施（其他）,泡粮措施,蒸粮措施,糖化措施,入槽车措施,发酵措施,馏酒措施,std_no,来源行
泡粮,工艺,示例异常A,反馈示例部门,示例措施A1,示例措施A2,,,,示例措施A3,STD-003,泡粮#1
蒸粮,设备,示例异常B,,,,示例措施B1,,,,STD-003,蒸粮#2
"""

QUALITY_CSV = """月份,日期,车间,班组,问题分类,问题梳理,改进措施,整改情况,反馈人,问题来源,是否纳入质量月报,备注,来源行
2025-01,2025-01-02,车间C,班组C1,工艺问题,示例问题一,示例措施一,,操作员丙,车间自查,是,,1月份#1
2025-02,2025-02-05,车间B,班组B1,卫生问题,示例问题二,示例措施二,,,,否,示例备注,2月份#1
"""

CCP_CSV = """序号,工序,关键控制点,管控要求,偏差应对措施,责任人,检查频次,来源行
1,示例工序A,示例控制点1,按示例规范执行,示例偏差措施1,操作员丁,每批次,明细#1
2,示例工序B,示例控制点2,按示例规范要求,示例偏差措施2,操作员戊,每锅,明细#2
"""

TABLES_KPI_CSV = """月份,优级率,主体酒率,人均产量,成本控制率,吨酒耗粮,吨酒耗水,吨酒耗电,吨酒综合能耗,安全事故,污水达标
2025-01,41.20,52.10,6.10,98.50,1.500,,,,0,100
2025-04,41.20,,,,1.5,,,,0,100
"""

TABLES_ANOMALY_CSV = """批次号,工序,现象,开始时间,结束时间,原因分析,处理措施,异常类型,清洗状态
BATCH-0001,发酵,发酵.延长发酵,2024-03-01,2024-04-10,检修停工，延长发酵,,,mapped
BATCH-0002,蒸粮,蒸粮.设备故障,2024-03-05,2024-03-20,示例设备故障,示例处置,设备,mapped
RAW-0001,泡粮,,2024-03-08,,水温偏高,,,unmapped
BATCH-0003,馏酒,馏酒.跑汽,2024-03-11,,跑汽,,,mapped
"""


@pytest.fixture
def tables_vault(tmp_path):
    t = tmp_path / "tables"
    t.mkdir()
    (t / "monthly_kpi.csv").write_text(TABLES_KPI_CSV, encoding="utf-8")
    (t / "anomaly_events.csv").write_text(TABLES_ANOMALY_CSV, encoding="utf-8")
    (t / "flavor_data.csv").write_text(FLAVOR_CSV, encoding="utf-8")
    (t / "std_param_thresholds.csv").write_text(STD_THRESHOLDS_CSV, encoding="utf-8")
    (t / "std_adjust_rules.csv").write_text(STD_ADJUST_CSV, encoding="utf-8")
    (t / "quality_check_results.csv").write_text(QUALITY_CSV, encoding="utf-8")
    (t / "ccp_responsibility.csv").write_text(CCP_CSV, encoding="utf-8")
    
    (tmp_path / "kpi.csv").write_text(KPI_CSV, encoding="utf-8")
    (tmp_path / "detail.csv").write_text(DETAIL_CSV, encoding="utf-8")
    (tmp_path / "std.json").write_text(
        json.dumps(STD_JSON, ensure_ascii=False), encoding="utf-8")
    return tmp_path


@pytest.fixture
def tables_module(tables_vault):
    cfg = DataModuleConfig(
        db_path=str(tables_vault / "baijiu_prod.db"),
        sources={
            "monthly_kpi": "tables/monthly_kpi.csv",
            "anomaly_events": "tables/anomaly_events.csv",
            "flavor": "tables/flavor_data.csv",
            "std_thresholds": "tables/std_param_thresholds.csv",
            "std_adjust_rules": "tables/std_adjust_rules.csv",
            "quality_check": "tables/quality_check_results.csv",
            "ccp_responsibility": "tables/ccp_responsibility.csv",
            
            "kpi_timeseries": "kpi.csv",
            "anomaly_detail": "detail.csv",
            "anomaly_std": "std.json",
        },
    )
    m = DataModule(cfg, str(tables_vault))
    m.build()
    return m


def test_tables_kpi_priority_over_timeseries(tables_module):
    
    r = tables_module.query_data("2025年1月优级率是多少")
    assert r.matched and r.rows[0]["yl_rate"] == 41.2
    assert r.rows[0]["zhujiu_rate"] == 52.1


def test_tables_anomaly_direct_load(tables_module, tables_vault):
    conn = sqlite3.connect(str(tables_vault / "baijiu_prod.db"))
    n = conn.execute("SELECT COUNT(*) FROM anomaly_events").fetchone()[0]
    status = dict(conn.execute(
        "SELECT clean_status, COUNT(*) FROM anomaly_events GROUP BY clean_status"))
    sym = conn.execute(
        "SELECT symptom FROM anomaly_events WHERE batch_no = 'BATCH-0001'"
    ).fetchone()[0]
    conn.close()
    assert n == 4
    assert status == {"mapped": 3, "unmapped": 1}
    assert sym == "发酵.延长发酵"


def test_tables_optional_tables_loaded(tables_module, tables_vault):
    conn = sqlite3.connect(str(tables_vault / "baijiu_prod.db"))
    cols_std = {r[1] for r in conn.execute("PRAGMA table_info(std_thresholds)")}
    assert {"condition", "clause", "note", "std_no"} <= cols_std
    n_std = conn.execute("SELECT COUNT(*) FROM std_thresholds").fetchone()[0]
    n_qc = conn.execute("SELECT COUNT(*) FROM quality_check").fetchone()[0]
    n_ccp = conn.execute("SELECT COUNT(*) FROM ccp_responsibility").fetchone()[0]
    qc_cat = conn.execute(
        "SELECT category FROM quality_check WHERE month = '2025-01'").fetchone()[0]
    conn.close()
    assert (n_std, n_qc, n_ccp) == (2, 2, 2)
    assert qc_cat == "工艺问题"


def test_tables_std_threshold_query(tables_module):
    
    r = tables_module.query_data("初蒸压力", sql_generator=lambda s, q:
                                  "SELECT param, lo, hi, unit, std_no, clause "
                                  "FROM std_thresholds WHERE param LIKE '%初蒸%'")
    assert r.matched and r.rows[0]["lo"] == 0.11 and r.rows[0]["std_no"] == "STD-002"


def test_build_idempotent(tables_module, tables_vault):
    
    tables_module.build()
    conn = sqlite3.connect(str(tables_vault / "baijiu_prod.db"))
    n = conn.execute("SELECT COUNT(*) FROM anomaly_events").fetchone()[0]
    conn.close()
    assert n == 4


def test_template_quality_check_month(tables_module):
    
    r = tables_module.query_data("8月份检核问题有多少")
    assert not r.matched and r.table == "quality_check" and r.source == "template"


def test_template_quality_check_with_data(tables_module):
    r = tables_module.query_data("1月份检核问题有多少")
    assert r.matched and r.rows[0]["cnt"] == 1


def test_template_quality_check_group(tables_module):
    r = tables_module.query_data("检核问题统计")
    assert r.matched and len(r.rows) == 2  


def test_process_diaoju_matches_liujiu(tables_module):
    
    r = tables_module.query_data("吊酒异常有多少次")
    assert r.matched and r.rows[0]["process"] == "馏酒"
    assert r.rows[0]["cnt"] == 1




def _fake_retrieval(qtype="data", fallback=True):
    return RetrievalResult(hits=[], context="", question_type=qtype,
                           fallback=fallback, fallback_reason="")


def test_engine_data_branch_priority_over_fallback():
    engine = QaEngine.__new__(QaEngine)
    ret = _fake_retrieval(qtype="data", fallback=True)  
    assert engine._select_system_branch(ret, "3月优级率") == DATA_PROMPT


def test_engine_user_message_with_data_block():
    engine = QaEngine.__new__(QaEngine)
    ret = _fake_retrieval()
    msg = engine._build_user_message("2025年5月优级率", ret,
                                     data_block="## 📊 结构化数据结果\n命中 1 行")
    assert "## 结构化数据结果（生产数据库）" in msg
    assert "## 📊 结构化数据结果" in msg
    assert "生产数据查询" in msg  # data type hint


def test_engine_user_message_no_result_notice():
    engine = QaEngine.__new__(QaEngine)
    msg = engine._build_user_message("2023年2月优级率", _fake_retrieval(),
                                     data_block=None)
    assert "结构化数据查询无结果" in msg


def test_engine_user_message_non_data_untouched():
    engine = QaEngine.__new__(QaEngine)
    msg = engine._build_user_message("什么是高级醇", _fake_retrieval(qtype="what"))
    assert "结构化数据结果" not in msg


def test_engine_run_data_query(module):
    engine = QaEngine.__new__(QaEngine)
    engine.data_module = module
    block, meta = engine._run_data_query(
        "2025年5月优级率是多少", _fake_retrieval())
    assert block and "[数据表: kpi_monthly | 2025-05]" in block
    assert meta["source"] == "template" and meta["rows"] == 1


def test_engine_run_data_query_no_module():
    engine = QaEngine.__new__(QaEngine)
    engine.data_module = None
    assert engine._run_data_query("2025年5月优级率", _fake_retrieval()) == (None, None)
    assert engine._run_data_query("什么是高级醇", _fake_retrieval(qtype="what")) == (None, None)
