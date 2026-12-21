"""Structured production data module (SQLite build and queries)."""

import csv
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from src.utils import DataModuleConfig




TABLE_DDL = {
    "kpi_monthly": """
        CREATE TABLE IF NOT EXISTS kpi_monthly (
            month TEXT PRIMARY KEY,      -- 月份，如 2025-01
            yl_rate REAL,                -- 优级率（%）
            zhujiu_rate REAL,            -- 主体酒率（%）
            per_capita REAL,             -- 人均产量
            cost_ctrl REAL,              -- 成本控制率
            grain_per_ton REAL,          -- 吨酒耗粮
            water_per_ton REAL,          -- 吨酒耗水
            elec_per_ton REAL,           -- 吨酒耗电
            energy_per_ton REAL,         -- 吨酒综合能耗
            safety_acc REAL,             -- 安全事故
            sewage_ok REAL               -- 污水达标
        )""",
    "anomaly_events": """
        CREATE TABLE IF NOT EXISTS anomaly_events (
            id INTEGER PRIMARY KEY,
            batch_no TEXT,               -- 生产批号
            process TEXT,                -- 工序（05-发酵 等原始编码）
            symptom TEXT,                -- 标准化现象（A 级清洗实体锚定名）
            start_time TEXT,             -- 异常开始时间
            end_time TEXT,               -- 异常结束时间
            cause TEXT,                  -- 原因分析
            treatment TEXT,              -- 处理措施及结果跟踪
            anomaly_type TEXT,           -- 异常类型
            clean_status TEXT            -- std_A（A级清洗匹配）/ raw（未标准化）
        );
        CREATE INDEX IF NOT EXISTS idx_anomaly_process ON anomaly_events(process);
        CREATE INDEX IF NOT EXISTS idx_anomaly_batch ON anomaly_events(batch_no);
        CREATE INDEX IF NOT EXISTS idx_anomaly_start ON anomaly_events(start_time);""",
    "flavor_data": """
        CREATE TABLE IF NOT EXISTS flavor_data (
            id INTEGER PRIMARY KEY,
            metric TEXT,                 -- 风味物质/指标
            value REAL,                  -- 数值
            unit TEXT,                   -- 单位
            condition TEXT,              -- 条件/场景
            sample_type TEXT,            -- 样品类型
            source_paper TEXT,           -- 来源论文
            data_type TEXT               -- 数据类型（实测值等）
        )""",
    
    "std_thresholds": """
        CREATE TABLE IF NOT EXISTS std_thresholds (
            id INTEGER PRIMARY KEY,
            process TEXT,                -- 工序（泡粮/蒸粮/摊粮/糖化培菌/粮糟混合/发酵/吊酒）
            param TEXT,                  -- 参数名
            lo REAL,                     -- 标准值下限（空=不适用，非 0）
            hi REAL,                     -- 标准值上限
            unit TEXT,                   -- 单位
            condition TEXT,              -- 适用条件
            timing TEXT,                 -- 检测时机/频次
            std_no TEXT,                  -- 标准编号
            clause TEXT,                 -- 源标准条款号
            page_ref TEXT,               -- 知识层页面锚点（site 工序页 wikilink）
            note TEXT                    -- 备注
        )""",
    "std_adjust_rules": """
        CREATE TABLE IF NOT EXISTS std_adjust_rules (
            id INTEGER PRIMARY KEY,
            process TEXT,                -- 工序（含 原料/全局 等枚举）
            anomaly_type TEXT,           -- 异常类型（工艺/设备/突发性停电/供汽…）
            anomaly_item TEXT,           -- 异常事项
            fix_other TEXT,              -- 解决措施（其他）
            fix_paoliang TEXT,           -- 泡粮措施
            fix_zhengliang TEXT,         -- 蒸粮措施
            fix_tanghua TEXT,            -- 糖化措施
            fix_rucaoche TEXT,           -- 入槽车措施
            fix_fajiao TEXT,             -- 发酵措施
            fix_liujiu TEXT,             -- 馏酒措施
            std_no TEXT,                  -- 标准编号
            source_row TEXT              -- 来源行（主键组分）
        )""",
    "quality_check": """
        CREATE TABLE IF NOT EXISTS quality_check (
            id INTEGER PRIMARY KEY,
            month TEXT,                  -- 月份 YYYY-MM
            date TEXT,                   -- 日期（文本区间已归一化）
            workshop TEXT,               -- 车间
            team TEXT,                   -- 班组
            category TEXT,               -- 问题分类（源表原词未归并）
            issue TEXT,                  -- 问题梳理
            improvement TEXT,            -- 改进措施
            rectification TEXT,          -- 整改情况（稀疏列）
            feedback_by TEXT,            -- 反馈人
            source TEXT,                 -- 问题来源
            in_monthly_report TEXT,      -- 是否纳入质量月报（稀疏列）
            note TEXT,                   -- 备注（稀疏列）
            source_row TEXT              -- 来源行（N月份#序号，主键组分）
        )""",
    "ccp_responsibility": """
        CREATE TABLE IF NOT EXISTS ccp_responsibility (
            id INTEGER PRIMARY KEY,
            seq INTEGER,                 -- 序号（源表原值；源数据第10/20/30行误记为 1/2/3，忠实保留不修）
            process TEXT,                -- 工序（泡粮/蒸粮/糖化培菌/入池发酵/吊酒）
            control_point TEXT,          -- 关键控制点
            requirement TEXT,            -- 管控要求
            deviation_action TEXT,       -- 偏差应对措施
            owner TEXT,                  -- 责任人
            check_freq TEXT,             -- 检查频次
            source_row TEXT              -- 来源行
        )""",
}


TABLE_LABELS = {
    "kpi_monthly": ("月度KPI", {
        "month": ("月份", "YYYY-MM"),
        "yl_rate": ("优级率", "%"),
        "zhujiu_rate": ("主体酒率", "%"),
        "per_capita": ("人均产量", ""),
        "cost_ctrl": ("成本控制率", ""),
        "grain_per_ton": ("吨酒耗粮", ""),
        "water_per_ton": ("吨酒耗水", ""),
        "elec_per_ton": ("吨酒耗电", ""),
        "energy_per_ton": ("吨酒综合能耗", ""),
        "safety_acc": ("安全事故", ""),
        "sewage_ok": ("污水达标", ""),
    }),
    "anomaly_events": ("异常事件明细", {
        "batch_no": ("生产批号", ""),
        "process": ("工序", "如 05-发酵"),
        "symptom": ("标准化现象", ""),
        "start_time": ("异常开始时间", "YYYY-MM-DD"),
        "end_time": ("异常结束时间", ""),
        "cause": ("原因分析", ""),
        "treatment": ("处理措施", ""),
        "anomaly_type": ("异常类型", ""),
        "clean_status": ("清洗状态", "std_A/raw"),
    }),
    "flavor_data": ("风味数据", {
        "metric": ("风味物质/指标", ""),
        "value": ("数值", ""),
        "unit": ("单位", ""),
        "condition": ("条件/场景", ""),
        "sample_type": ("样品类型", ""),
        "source_paper": ("来源论文", ""),
        "data_type": ("数据类型", ""),
    }),
    "std_thresholds": ("工艺标准阈值", {
        "process": ("工序", ""),
        "param": ("参数名", ""),
        "lo": ("标准值下限", ""),
        "hi": ("标准值上限", ""),
        "unit": ("单位", ""),
        "condition": ("适用条件", ""),
        "timing": ("检测时机/频次", ""),
        "std_no": ("标准编号", ""),
        "clause": ("条款号", ""),
        "page_ref": ("知识层页面", ""),
        "note": ("备注", ""),
    }),
    "std_adjust_rules": ("生产调整规则", {
        "process": ("工序", ""),
        "anomaly_type": ("异常类型", ""),
        "anomaly_item": ("异常事项", ""),
        "fix_other": ("解决措施（其他）", ""),
        "fix_paoliang": ("泡粮措施", ""),
        "fix_zhengliang": ("蒸粮措施", ""),
        "fix_tanghua": ("糖化措施", ""),
        "fix_rucaoche": ("入槽车措施", ""),
        "fix_fajiao": ("发酵措施", ""),
        "fix_liujiu": ("馏酒措施", ""),
        "std_no": ("标准编号", ""),
        "source_row": ("来源行", ""),
    }),
    "quality_check": ("质量检核问题台账", {
        "month": ("月份", "YYYY-MM"),
        "date": ("日期", ""),
        "workshop": ("车间", ""),
        "team": ("班组", ""),
        "category": ("问题分类", "源表原词未归并"),
        "issue": ("问题梳理", ""),
        "improvement": ("改进措施", ""),
        "rectification": ("整改情况", ""),
        "feedback_by": ("反馈人", ""),
        "source": ("问题来源", ""),
        "in_monthly_report": ("是否纳入质量月报", ""),
        "note": ("备注", ""),
        "source_row": ("来源行", ""),
    }),
    "ccp_responsibility": ("关键控制点责任矩阵", {
        "seq": ("序号", ""),
        "process": ("工序", ""),
        "control_point": ("关键控制点", ""),
        "requirement": ("管控要求", ""),
        "deviation_action": ("偏差应对措施", ""),
        "owner": ("责任人", ""),
        "check_freq": ("检查频次", ""),
        "source_row": ("来源行", ""),
    }),
}


TABLE_ANCHOR_COL = {
    "kpi_monthly": "month",
    "anomaly_events": "batch_no",
    "flavor_data": "id",
    "std_thresholds": "param",
    "std_adjust_rules": "anomaly_item",
    "quality_check": "source_row",
    "ccp_responsibility": "control_point",
}


_OPTIONAL_COL_MAPS = {
    "std_thresholds": {
        "工序": "process", "参数名": "param", "标准值下限": "lo", "标准值上限": "hi",
        "单位": "unit", "适用条件": "condition", "检测时机/频次": "timing",
        "std_no": "std_no", "clause": "clause", "page_ref": "page_ref", "备注": "note",
    },
    "std_adjust_rules": {
        "工序": "process", "异常类型": "anomaly_type", "异常事项": "anomaly_item",
        "解决措施（其他）": "fix_other", "泡粮措施": "fix_paoliang",
        "蒸粮措施": "fix_zhengliang", "糖化措施": "fix_tanghua",
        "入槽车措施": "fix_rucaoche", "发酵措施": "fix_fajiao",
        "馏酒措施": "fix_liujiu", "std_no": "std_no", "来源行": "source_row",
    },
    "quality_check": {
        "月份": "month", "日期": "date", "车间": "workshop", "班组": "team",
        "问题分类": "category", "问题梳理": "issue", "改进措施": "improvement",
        "整改情况": "rectification", "反馈人": "feedback_by", "问题来源": "source",
        "是否纳入质量月报": "in_monthly_report", "备注": "note", "来源行": "source_row",
    },
    "ccp_responsibility": {
        "序号": "seq", "工序": "process", "关键控制点": "control_point",
        "管控要求": "requirement", "偏差应对措施": "deviation_action",
        "责任人": "owner", "检查频次": "check_freq", "来源行": "source_row",
    },
}


_KPI_SRC = "kpi_timeseries"          
_KPI_TABLES_SRC = "monthly_kpi"      
_ANOMALY_DETAIL_SRC = "anomaly_detail"    
_ANOMALY_STD_SRC = "anomaly_std"          
_ANOMALY_TABLES_SRC = "anomaly_events"    
_FLAVOR_SRC = "flavor"





_MONTH_FULL_RE = re.compile(r"(20\d{2})\s*[-/年.]\s*(1[0-2]|0?[1-9])\s*月?")
_MONTH_ONLY_RE = re.compile(r"(?<!\d)(1[0-2]|0?[1-9])\s*月")
_YEAR_RE = re.compile(r"(20\d{2})\s*年")
_KPI_WORDS = ["优级率", "主体酒率", "人均产量", "成本控制率", "吨酒耗粮", "吨酒耗水",
              "吨酒耗电", "综合能耗", "安全事故", "污水达标"]

_KPI_COLUMNS = {
    "优级率": "yl_rate", "主体酒率": "zhujiu_rate", "人均产量": "per_capita",
    "成本控制率": "cost_ctrl", "吨酒耗粮": "grain_per_ton", "吨酒耗水": "water_per_ton",
    "吨酒耗电": "elec_per_ton", "综合能耗": "energy_per_ton",
    "安全事故": "safety_acc", "污水达标": "sewage_ok",
}

_WORKSHOPS = ("车间A", "车间B", "车间C", "车间D", "车间E", "车间F")
_AGG_WORDS = ["多少", "几次", "次数", "统计", "分布", "趋势", "记录", "情况", "频繁",
              "几条", "多少条"]   

_PROCESS_COND = {
    "泡粮": "process LIKE '%泡粮%'",
    "蒸粮": "process LIKE '%蒸粮%'",
    "摊晾": "(process LIKE '%摊%')",
    "摊粮": "(process LIKE '%摊%')",
    "糖化": "process LIKE '%糖化%'",
    "入箱": "process LIKE '%糖化%'",
    "入池": "(process LIKE '%入池%' OR process LIKE '%入槽%')",
    "入槽": "process LIKE '%入槽%'",
    "粮糟": "process LIKE '%粮糟%'",
    "发酵": "process LIKE '%发酵%'",
    "吊酒": "process LIKE '%馏酒%'",
    "馏酒": "process LIKE '%馏酒%'",
}


def _parse_month(query: str):
    
    m = _MONTH_FULL_RE.search(query)
    if m:
        start = f"{m.group(1)}-{int(m.group(2)):02d}"
        rng = re.search(re.escape(m.group(0)) + r"\s*[-~—至]\s*(0?[1-9]|1[0-2])\s*月",
                        query)
        if rng:
            return start, "range", f"{m.group(1)}-{int(rng.group(1)):02d}"
        return start, "exact", None
    m = _MONTH_ONLY_RE.search(query)
    if m:
        return f"-{int(m.group(1)):02d}", "month_only", None
    m = _YEAR_RE.search(query)
    if m:
        return f"{m.group(1)}", "year_only", None
    return None, None, None


def _process_where(query: str) -> str:
    
    for kw, cond in _PROCESS_COND.items():
        if kw in query:
            return cond
    return ""




@dataclass
class DataQueryResult:
    
    matched: bool = False
    table: str = ""
    rows: list = field(default_factory=list)
    sql: str = ""
    source: str = ""      # "template" | "nl2sql"
    error: str = ""


class DataModule:
    

    def __init__(self, cfg: DataModuleConfig, vault_path: str):
        self.cfg = cfg
        self.vault_path = Path(vault_path)
        self.db_path = Path(cfg.db_path)

    

    def _source_path(self, key: str):
        
        rel = (self.cfg.sources or {}).get(key, "")
        if not rel:
            return None
        p = (self.vault_path / rel).resolve()
        return p if p.exists() else None

    def _resolve_source(self, *keys: str):
        
        for key in keys:
            p = self._source_path(key)
            if p:
                return p
        return None

    def build(self) -> dict:
        
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        try:
            for ddl in TABLE_DDL.values():
                conn.executescript(ddl)
            for table in TABLE_DDL:
                conn.execute(f"DELETE FROM {table}")
            stats = {}
            stats["kpi_monthly"] = self._load_kpi(conn)
            stats["anomaly_events"] = self._load_anomaly(conn)
            stats["flavor_data"] = self._load_flavor(conn)
            for table in ("std_thresholds", "std_adjust_rules",
                          "quality_check", "ccp_responsibility"):
                stats[table] = self._load_optional(conn, table)
            conn.commit()
        finally:
            conn.close()
        return stats

    def ensure_ready(self):
        
        if not self.db_path.exists():
            self.build()
            return
        if not self.cfg.auto_build:
            return
        db_mtime = self.db_path.stat().st_mtime
        stale = False
        for key in (self.cfg.sources or {}):
            p = self._source_path(key)
            if p and p.stat().st_mtime > db_mtime:
                stale = True
                break
        if stale:
            self.build()

    def _load_kpi(self, conn) -> int:
        
        p = self._resolve_source(_KPI_TABLES_SRC, _KPI_SRC)
        if not p:
            print("[DataModule] 未找到 KPI 源（monthly_kpi/kpi_timeseries），"
                  "跳过 kpi_monthly", flush=True)
            return 0
        rows = []
        with open(p, encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                rows.append((
                    rec.get("月份", "").strip(),
                    _num(rec.get("优级率")), _num(rec.get("主体酒率")),
                    _num(rec.get("人均产量")), _num(rec.get("成本控制率")),
                    _num(rec.get("吨酒耗粮")), _num(rec.get("吨酒耗水")),
                    _num(rec.get("吨酒耗电")), _num(rec.get("吨酒综合能耗")),
                    _num(rec.get("安全事故")), _num(rec.get("污水达标")),
                ))
        conn.executemany(
            "INSERT OR REPLACE INTO kpi_monthly VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def _load_anomaly(self, conn) -> int:
        
        tables_p = self._resolve_source(_ANOMALY_TABLES_SRC)
        if tables_p:
            return self._load_anomaly_tables(conn, tables_p)
        detail_p = self._source_path(_ANOMALY_DETAIL_SRC)
        if not detail_p:
            print("[DataModule] 未找到异常事件源，跳过 anomaly_events", flush=True)
            return 0
        std_p = self._source_path(_ANOMALY_STD_SRC)
        std_map = {}
        if std_p:
            with open(std_p, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                for rec in data:
                    key = (str(rec.get("batch", "")), str(rec.get("process", "")),
                           str(rec.get("start", ""))[:10])
                    sym = ""
                    entities = rec.get("entities") or []
                    if entities:
                        sym = str(entities[0].get("name", ""))
                    std_map[key] = sym
        rows = []
        with open(detail_p, encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                batch = (rec.get("生产批号") or "").strip()
                proc = (rec.get("工序") or "").strip()
                start = (rec.get("异常开始时间") or "").strip()
                key = (batch, proc, start[:10])
                if key in std_map:
                    status, sym = "std_A", std_map[key]
                else:
                    status, sym = "raw", ""
                rows.append((batch, proc, sym, start,
                             (rec.get("异常结束时间") or "").strip(),
                             (rec.get("原因分析") or "").strip(),
                             (rec.get("处理措施及结果跟踪") or "").strip(),
                             (rec.get("异常类型") or "").strip(), status))
        conn.executemany(
            "INSERT INTO anomaly_events (batch_no, process, symptom, start_time,"
            " end_time, cause, treatment, anomaly_type, clean_status)"
            " VALUES (?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def _load_anomaly_tables(self, conn, p) -> int:
        
        rows = []
        with open(p, encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                rows.append((
                    (rec.get("批次号") or "").strip(),
                    (rec.get("工序") or "").strip(),
                    (rec.get("现象") or "").strip(),
                    (rec.get("开始时间") or "").strip(),
                    (rec.get("结束时间") or "").strip(),
                    (rec.get("原因分析") or "").strip(),
                    (rec.get("处理措施") or "").strip(),
                    (rec.get("异常类型") or "").strip(),
                    (rec.get("清洗状态") or "").strip(),
                ))
        conn.executemany(
            "INSERT INTO anomaly_events (batch_no, process, symptom, start_time,"
            " end_time, cause, treatment, anomaly_type, clean_status)"
            " VALUES (?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def _load_flavor(self, conn) -> int:
        p = self._source_path(_FLAVOR_SRC)
        if not p:
            print("[DataModule] 未找到风味数据源，跳过 flavor_data", flush=True)
            return 0
        rows = []
        with open(p, encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                rows.append((
                    (rec.get("风味物质/指标") or "").strip(),
                    _num(rec.get("数值")),
                    (rec.get("单位") or "").strip(),
                    (rec.get("条件/场景") or "").strip(),
                    (rec.get("样品类型") or "").strip(),
                    (rec.get("来源论文") or "").strip(),
                    (rec.get("数据类型") or "").strip(),
                ))
        conn.executemany(
            "INSERT INTO flavor_data (metric, value, unit, condition, sample_type,"
            " source_paper, data_type) VALUES (?,?,?,?,?,?,?)", rows)
        return len(rows)

    def _load_optional(self, conn, table: str) -> int:
        
        p = self._source_path(table)
        if not p:
            return 0
        colmap = _OPTIONAL_COL_MAPS[table]
        with open(p, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = [h for h in colmap if h not in (reader.fieldnames or [])]
            if missing:
                print(f"[DataModule] {table} 源表头缺少 {missing}，跳过（实际表头: {reader.fieldnames}）",
                      flush=True)
                return 0
            cols = [colmap[h] for h in reader.fieldnames if h in colmap]
            rows = []
            for rec in reader:
                rows.append(tuple(_num(rec.get(h)) if _is_num_col(colmap[h])
                                  else (rec.get(h) or "").strip() for h in reader.fieldnames
                                  if h in colmap))
        conn.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES "
                         f"({','.join('?' * len(cols))})", rows)
        return len(rows)

    

    def _loaded_tables(self) -> list:
        
        tables = []
        try:
            conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
            try:
                for (name,) in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"):
                    if name in TABLE_LABELS:
                        (n,) = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()
                        if n > 0:
                            tables.append(name)
            finally:
                conn.close()
        except sqlite3.Error:
            return []
        return tables

    def query_data(self, query: str, sql_generator=None) -> DataQueryResult:
        
        sql, table, source = self._match_template(query)
        if sql:
            result = self._execute(sql, table, source)
            if result.matched:
                return result
            
            result.error = f"表 {table} 中无该时段/批次记录"
            return result
        if sql_generator is None:
            return DataQueryResult(matched=False, error="未配置 SQL 生成器")
        tables = self._loaded_tables()
        if not tables:
            return DataQueryResult(matched=False, error="数据库为空（未构建或全部源缺失）")
        try:
            raw_sql = sql_generator(self._schema_text(tables), query)
        except Exception as e:
            return DataQueryResult(matched=False, error=f"NL2SQL 生成失败: {e}")
        ok, reason = _sanitize_sql(raw_sql, set(tables))
        if not ok:
            return DataQueryResult(matched=False, error=f"SQL 未通过校验: {reason}")
        
        return self._execute(raw_sql.strip().rstrip(";").strip(), "", "nl2sql")

    def _match_template(self, query: str):
        
        month, mtype, month_end = _parse_month(query)
        kpi_q = any(w in query for w in _KPI_WORDS)

        
        
        if kpi_q and any(w in query for w in ("平均", "均值")):
            col = next((c for w, c in _KPI_COLUMNS.items() if w in query), None)
            if col:
                if month and mtype == "year_only":
                    return (f"SELECT ROUND(AVG({col}), 2) AS v FROM kpi_monthly "
                            f"WHERE month LIKE '{month}-%'", "kpi_monthly", "template")
                if not month:
                    return (f"SELECT ROUND(AVG({col}), 2) AS v FROM kpi_monthly",
                            "kpi_monthly", "template")
        
        if kpi_q and any(w in query for w in ("最高", "最大", "最低", "最小")):
            col = next((c for w, c in _KPI_COLUMNS.items() if w in query), None)
            if col:
                fn = "MAX" if any(w in query for w in ("最高", "最大")) else "MIN"
                where = (f" WHERE month LIKE '{month}-%'"
                         if month and mtype == "year_only" else "")
                return (f"SELECT month, {fn}({col}) AS v FROM kpi_monthly{where} "
                        f"GROUP BY month ORDER BY v DESC LIMIT 1",
                        "kpi_monthly", "template")
        
        if kpi_q and mtype:
            if mtype == "exact":
                return (f"SELECT * FROM kpi_monthly WHERE month = '{month}'",
                        "kpi_monthly", "template")
            if mtype == "range":
                return (f"SELECT * FROM kpi_monthly "
                        f"WHERE month BETWEEN '{month}' AND '{month_end}'",
                        "kpi_monthly", "template")
            if mtype == "month_only":
                return (f"SELECT * FROM kpi_monthly WHERE month LIKE '{month}'",
                        "kpi_monthly", "template")
            return (f"SELECT * FROM kpi_monthly WHERE month LIKE '{month}-%'",
                    "kpi_monthly", "template")
        
        if kpi_q:
            return ("SELECT * FROM kpi_monthly ORDER BY month", "kpi_monthly", "template")

        
        if any(w in query for w in ("异常", "故障", "事故", "事件")) \
                and any(w in query for w in _AGG_WORDS):
            proc_cond = _process_where(query)
            proc_and = f" AND {proc_cond}" if proc_cond else ""
            where = f" WHERE {proc_cond}" if proc_cond else ""
            
            atyp = next((w for w in ("设备异常", "生产异常") if w in query), None)
            if atyp:
                ypat = f" AND start_time LIKE '{month}-%'" if month and mtype == "year_only" else ""
                return (f"SELECT anomaly_type, COUNT(*) AS cnt FROM anomaly_events"
                        f" WHERE anomaly_type = '{atyp}'{ypat}{proc_and}"
                        f" GROUP BY anomaly_type", "anomaly_events", "template")
            
            
            try:
                conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                try:
                    syms = [r[0] for r in conn.execute(
                        "SELECT DISTINCT symptom FROM anomaly_events").fetchall()]
                finally:
                    conn.close()
            except sqlite3.Error:
                syms = []
            
            hit = next((s for s in syms
                        if s and (s in query or s.split(".", 1)[-1] in query)), None)
            if hit:
                if month and mtype in ("exact", "year_only"):
                    ypat = f" AND start_time LIKE '{month}-%'"
                else:
                    ypat = ""
                if any(w in query for w in ("总共有", "合计", "总共", "一共")):
                    
                    return (f"SELECT COUNT(*) AS cnt FROM anomaly_events"
                            f" WHERE symptom LIKE '%{hit}%'{ypat}{proc_and}",
                            "anomaly_events", "template")
                return (f"SELECT symptom, COUNT(*) AS cnt FROM anomaly_events"
                        f" WHERE symptom LIKE '%{hit}%'{ypat}{proc_and}"
                        f" GROUP BY symptom", "anomaly_events", "template")
            if month and mtype == "year_only":
                return (f"SELECT process, COUNT(*) AS cnt FROM anomaly_events"
                        f" WHERE start_time LIKE '{month}-%'{proc_and}"
                        f" GROUP BY process ORDER BY cnt DESC", "anomaly_events", "template")
            if month and mtype in ("exact", "month_only"):
                pat = f"{month}-%" if mtype == "exact" else f"%{month}-%"
                return (f"SELECT process, COUNT(*) AS cnt FROM anomaly_events"
                        f" WHERE start_time LIKE '{pat}'{proc_and}"
                        f" GROUP BY process ORDER BY cnt DESC",
                        "anomaly_events", "template")
            return (f"SELECT process, COUNT(*) AS cnt FROM anomaly_events{where}"
                    f" GROUP BY process ORDER BY cnt DESC", "anomaly_events", "template")

        
        if "检核" in query:
            
            ws = next((w for w in _WORKSHOPS if w in query), None)
            if ws:
                wcond = f" AND workshop LIKE '%{ws}%'"
                if month and mtype == "exact":
                    return (f"SELECT workshop, COUNT(*) AS cnt FROM quality_check"
                            f" WHERE month = '{month}'{wcond} GROUP BY workshop",
                            "quality_check", "template")
                return (f"SELECT workshop, COUNT(*) AS cnt FROM quality_check"
                        f" WHERE 1=1{wcond} GROUP BY workshop", "quality_check", "template")
            
            if self.db_path.exists():
                try:
                    conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                    try:
                        cats = [r[0] for r in conn.execute(
                            "SELECT DISTINCT category FROM quality_check").fetchall()]
                    finally:
                        conn.close()
                except sqlite3.Error:
                    cats = []
                hit = next((c for c in cats if c and c in query), None)
                if hit:
                    return (f"SELECT category, COUNT(*) AS cnt FROM quality_check"
                            f" WHERE category LIKE '%{hit}%' GROUP BY category",
                            "quality_check", "template")
            if month:
                if mtype == "exact":
                    pat = month
                elif mtype == "month_only":
                    pat = f"%{month}"
                else:
                    pat = f"{month}-%"
                return (f"SELECT month, COUNT(*) AS cnt FROM quality_check"
                        f" WHERE month LIKE '{pat}' GROUP BY month",
                        "quality_check", "template")
            return ("SELECT month, COUNT(*) AS cnt FROM quality_check"
                    " GROUP BY month ORDER BY month", "quality_check", "template")

        
        if self.db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                try:
                    metrics = [r[0] for r in conn.execute(
                        "SELECT DISTINCT metric FROM flavor_data").fetchall()]
                finally:
                    conn.close()
            except sqlite3.Error:
                metrics = []
            hit = next((m for m in metrics if m and m in query), None)
            if hit:
                return (f"SELECT * FROM flavor_data WHERE metric LIKE '%{hit}%'",
                        "flavor_data", "template")

        
        
        if any(w in query for w in ("标准", "阈值", "范围")) and self.db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                try:
                    params = [r[0] for r in conn.execute(
                        "SELECT DISTINCT param FROM std_thresholds").fetchall()]
                finally:
                    conn.close()
            except sqlite3.Error:
                params = []
            
            hit = next((p for p in params
                        if p and (p in query
                                  or re.sub(r"[（(].*?[）)]", "", p) in query)), None)
            if hit:
                return (f"SELECT * FROM std_thresholds WHERE param LIKE '%{hit}%'",
                        "std_thresholds", "template")
        return None, None, None

    def _execute(self, sql: str, table: str, source: str) -> DataQueryResult:
        
        if "limit" not in sql.lower():
            sql += f" LIMIT {self.cfg.max_rows}"
        try:
            conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                rows = [dict(r) for r in conn.execute(sql).fetchall()]
            finally:
                conn.close()
        except sqlite3.Error as e:
            return DataQueryResult(matched=False, table=table, sql=sql,
                                   source=source, error=f"SQL 执行失败: {e}")
        if not rows:
            return DataQueryResult(matched=False, table=table, sql=sql, source=source)
        return DataQueryResult(matched=True, table=table or _table_from_sql(sql),
                               rows=rows, sql=sql, source=source)

    

    def format_block(self, result: DataQueryResult) -> str:
        
        if not result.matched or not result.rows or result.table not in TABLE_LABELS:
            return ""
        label, colmap = TABLE_LABELS[result.table]
        cols = list(result.rows[0].keys())
        headers = [colmap.get(c, (c, ""))[0] for c in cols]
        lines = [f"## 📊 结构化数据结果（生产数据库）", "",
                 f"查询：{label}（`{result.table}`），命中 {len(result.rows)} 行", "",
                 "| " + " | ".join(headers) + " |",
                 "|---" * len(cols) + "|"]
        for row in result.rows:
            cells = []
            for c in cols:
                v = row[c]
                if v is None:
                    cells.append("—")
                elif isinstance(v, float):
                    cells.append(f"{v:g}")
                else:
                    cells.append(_clip(str(v), 50))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("行锚点（引用数值时使用）：")
        for i, row in enumerate(result.rows):
            anchor = _anchor(result.table, row)
            if not anchor:
                anchor = f"#{i + 1}"  
            lines.append(f"- [数据表: {result.table} | {anchor}]")
        lines.append("")
        lines.append("以上数值来自生产数据库（SQLite，实例层权威源）。")
        return "\n".join(lines)

    def _schema_text(self, tables: list) -> str:
        
        parts = []
        for t in tables:
            label, cols = TABLE_LABELS[t]
            col_lines = "\n".join(
                f"  - {c}（{zh}）" for c, (zh, _u) in cols.items())
            parts.append(f"表 {t}（{label}）:\n{col_lines}")
        return "\n\n".join(parts) + """

规则：
- 只允许生成一条 SELECT 语句，禁止 INSERT/UPDATE/DELETE/DROP 与子查询嵌套；
- 时间列为 TEXT：月格式 'YYYY-MM'，日期格式 'YYYY-MM-DD'，模糊匹配用 LIKE；
  示例：「2025年8月」→ month = '2025-08'；「8月」→ month LIKE '%-08'；「2025年」→ month LIKE '2025-%'；
- 查不到所需列时，仅输出 NO_COLUMN；不要输出任何解释或 markdown 代码块。"""




def _num(v):
    
    if v is None:
        return None
    s = str(v).strip().replace(",", "")
    if s == "" or s in ("—", "-", "None", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return s


def _is_num_col(col: str) -> bool:
    return col in ("lo", "hi", "seq")


def _clip(s: str, n: int) -> str:
    s = s.replace("\n", " ").replace("|", "\\|")
    return s if len(s) <= n else s[:n] + "…"


def _anchor(table: str, row: dict) -> str:
    
    col = TABLE_ANCHOR_COL.get(table, "id")
    v = row.get(col)
    if v is None or v == "":
        v = row.get("id")
    if v is None or v == "":
        return ""
    return str(v)


def _table_from_sql(sql: str) -> str:
    m = re.search(r"\bfrom\s+([a-z_]+)", sql, re.I)
    return m.group(1) if m else ""


def _sanitize_sql(sql: str, allowed_tables: set):
    
    if not sql:
        return False, "空 SQL"
    s = sql.strip().rstrip(";").strip()
    lowered = s.lower()
    for bad in ("--", "/*", "*/", "union", "insert", "update", "delete",
                "drop", "alter", "create", "attach", "detach", "pragma",
                "vacuum", "replace", "grant", "exec", "load"):
        if bad in lowered:
            return False, f"含禁用词 {bad}"
    if not re.match(r"^select\b", lowered):
        return False, "只允许 SELECT"
    tables = set(re.findall(r"\b(?:from|join)\s+([a-z_]+)", lowered))
    if not tables or not tables <= allowed_tables:
        return False, f"表白名单外: {tables - allowed_tables}"
    if not re.match(r"^[\w\s,.*()<>=!%':\[\]+\-]+$", s):
        return False, "含非法字符"
    return True, ""


# ── CLI ──

def main():
    import argparse
    from src.utils import Config
    parser = argparse.ArgumentParser(description="构建生产数据库 baijiu_prod.db")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--force", action="store_true", help="无条件重建")
    args = parser.parse_args()
    cfg = Config.from_yaml(args.config)
    module = DataModule(cfg.data_module, cfg.vault.path)
    if args.force or not module.db_path.exists():
        stats = module.build()
    else:
        print(f"{module.db_path} 已存在（用 --force 重建）")
        return
    print("构建完成：")
    for table, n in stats.items():
        print(f"  {table}: {n} 行")


if __name__ == "__main__":
    main()
