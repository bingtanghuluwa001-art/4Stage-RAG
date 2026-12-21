"""Tests for data-module template extensions."""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_module import DataModule


@pytest.fixture()
def dm(tmp_path):
    
    db = tmp_path / "test_b.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
    CREATE TABLE kpi_monthly (month TEXT, yl_rate REAL, zhujiu_rate REAL,
        per_capita REAL, cost_ctrl REAL, grain_per_ton REAL, water_per_ton REAL,
        elec_per_ton REAL, energy_per_ton REAL, safety_acc REAL, sewage_ok REAL);
    INSERT INTO kpi_monthly VALUES ('2025-01',41.2,52.1,6.1,98.5,1.5,18.0,210.0,0.31,0,100);
    INSERT INTO kpi_monthly VALUES ('2025-02',39.8,51.6,6.0,98.1,1.52,18.4,215.0,0.33,0,100);
    CREATE TABLE anomaly_events (batch_no TEXT, process TEXT, symptom TEXT,
        start_time TEXT, anomaly_type TEXT, clean_status TEXT);
    INSERT INTO anomaly_events VALUES ('b1','泡粮','泡粮.水温偏高','2025-05-01','', 'mapped');
    INSERT INTO anomaly_events VALUES ('b2','蒸粮','蒸粮.水温偏高','2024-05-01','设备异常', 'mapped');
    CREATE TABLE quality_check (id INTEGER, month TEXT, workshop TEXT,
        category TEXT, issue TEXT);
    INSERT INTO quality_check VALUES (1,'2025-08','车间C','工艺问题','x');
    INSERT INTO quality_check VALUES (2,'2025-08','车间C','卫生问题','y');
    CREATE TABLE std_thresholds (id INTEGER, process TEXT, param TEXT, lo REAL,
        hi REAL, unit TEXT, condition TEXT, page_ref TEXT);
    INSERT INTO std_thresholds VALUES (1,'泡粮','泡粮桶间温差',NULL,2.5,'℃','','[[10.wiki/site/01-泡粮工序]]');
    INSERT INTO std_thresholds VALUES (2,'蒸粮','焖粮水温',48.0,58.0,'℃','','[[10.wiki/site/02-蒸粮工序]]');
    """)
    conn.commit()
    conn.close()

    class _Cfg:
        db_path = str(db)
        max_rows = 20
        enabled = True

    m = DataModule(_Cfg(), "")
    return m


def _sql(dm, q):
    r = dm.query_data(q, sql_generator=None)
    return r.sql if r.matched else None


def test_kpi_avg_template(dm):
    sql = _sql(dm, "2025年优级率的平均值是多少？")
    assert sql and "AVG(yl_rate)" in sql


def test_kpi_extreme_template(dm):
    sql = _sql(dm, "2025年优级率最高的月份是哪个月？")
    assert sql and "MAX(yl_rate)" in sql


def test_kpi_month_still_works(dm):
    sql = _sql(dm, "2025年1月的优级率是多少？")
    assert sql and "month = '2025-01'" in sql


def test_quality_workshop_template(dm):
    sql = _sql(dm, "2025年8月车间C的检核问题有多少条？")
    assert sql and "workshop LIKE '%车间C%'" in sql


def test_quality_category_template(dm):
    sql = _sql(dm, "2025年工艺问题的检核记录有多少条？")
    assert sql and "category LIKE '%工艺问题%'" in sql


def test_anomaly_year_window(dm):
    sql = _sql(dm, "2025年泡粮工序的异常记录有多少条？")
    assert sql and "start_time LIKE '2025-%'" in sql and "泡粮" in sql


def test_anomaly_symptom_sum(dm):
    r = dm.query_data("2025年水温偏高的异常总共有多少条？", sql_generator=None)
    assert r.matched and r.rows[0]["cnt"] == 1   


def test_anomaly_type_template(dm):
    r = dm.query_data("2024年设备异常的记录有多少条？", sql_generator=None)
    assert r.matched and r.rows[0]["cnt"] == 1


def test_std_param_template(dm):
    r = dm.query_data("泡粮桶间温差的标准是多少？", sql_generator=None)
    assert r.matched and r.table == "std_thresholds"
    assert r.rows[0]["hi"] == 2.5


def test_std_param_brackets(dm):
    
    sql = _sql(dm, "焖粮水温的标准是多少？")
    assert sql and "焖粮水温" in sql


def test_month_parse_two_digit():
    
    from src.data_module import _parse_month
    assert _parse_month("2025年11月的优级率是多少？") == ("2025-11", "exact", None)
    assert _parse_month("2025年12月的主体酒率是多少？") == ("2025-12", "exact", None)
    assert _parse_month("11月份检核问题有多少条？") == ("-11", "month_only", None)
    assert _parse_month("2025年3月的优级率是多少？") == ("2025-03", "exact", None)
    assert _parse_month("3月份") == ("-03", "month_only", None)
