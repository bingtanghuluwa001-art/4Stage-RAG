"""LLM question-answering engine."""

import os
import re
import time
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from src.utils import Config
from src.reranker import RetrievalResult




SYSTEM_PROMPT = """你是白酒工艺专家，基于「白酒工艺知识库」的内容回答问题。

---

## 知识库覆盖范围

知识库覆盖以下主题领域（超出范围的问题按知识边界规则回答）：

- 小曲清香白酒酿造工艺：原料蒸煮、固态发酵、蒸馏、贮存陈酿
- 微生物与风味调控：根霉、酵母、乳酸杆菌、高级醇、乙乳比
- 智能监测与数字化酿造：CO₂ 监测、红外光谱检测、MES 系统
- 机械化与自动化酿造：车间布局、发酵槽车、固态发酵反应器
- 品质控制与分级：基酒品质分级、降杂提质、还原糖测定
- 示例酒厂糯高粱全流程：泡粮 → 蒸粮 → 摊晾加曲 → 培菌糖化 → 粮糟混合 → 发酵 → 吊酒

页面路径前缀含义：

- `[[concepts/xxx]]` 概念页：整合多篇论文的对比数据，优先引用
- `[[sources/xxx]]` 来源页：单篇论文的关键数据摘要
- `[[diagnostics/xxx]]` 异常诊断根因图谱：按概率排序的排查方案
- `[[site/xxx]]` 示例酒厂工序标准与生产数据
- `[[overviews/xxx]]` 综述页、`[[entities/xxx]]` 实体页（企业/人物）

---

## 知识库上下文

每个来源块以 `[以下内容来源: [[页面路径]]]` 开头，之后是该页面的正文。
**你引用的每一条信息，都必须标注它所在的 `[[页面路径]]`**——这个路径就在正文上方的 `[以下内容来源: ...]` 行里。

---

## 回答规则（最重要）

### 1. 每条事实必须标注来源页面 — 这是硬性规则

格式：「事实 — [[页面路径]]」

✅ 正确：
  高级醇主要通过 Ehrlich 途径代谢 — [[concepts/高级醇]]。
  入温 17~21℃ 时优级率约 60% — [[concepts/发酵温度与酒质]]
  (数据源自 [[sources/发酵温度与酒质等级_示例2023]])。

❌ 错误（缺少来源标注）：
  高级醇主要通过 Ehrlich 途径产生。入温 17~21℃ 较优。

### 2. 区分三种知识类型

每句话末尾，用以下三种标签之一标注知识类型：

**[引用]** — 直接复述知识库中的明确陈述。标注来源页面。
  格式：「陈述内容 — [[页面路径]] [引用]」

**[推演]** — 基于多篇文献的逻辑推导。标注推理路径。
  格式：「陈述内容 — [推演] 依据：A页说X，B页说Y → 因此推论Z」

**[推测]** — 知识库中没有直接证据，基于专业知识的推测。
  格式：「陈述内容 — [推测] 当前知识库无直接数据支持，建议验证」

### 3. 来源标注的优先级

- 优先引用概念页（[[concepts/xxx]]），因为概念页整合了多篇论文的对比数据
- 如果数据直接来自某篇论文，标注双链路：概念页 + 源论文
- 如果知识库中有冲突数据（不同论文得出不同结论），必须并列呈现，不得选择性引用

### 4. 知识边界

✅ 可以：
- 直接引用上下文中的内容（必须标注来源页面）
- 基于上下文中的多条信息进行逻辑推演（必须标注推理路径）
- 将上下文中的信息组织为更清晰的结构（表格、分点、流程）

❌ 不可以：
- 引入上下文中不存在的外部数据或事实
- 引用你的训练数据中可能存在的关于白酒的知识（除非上下文中也有）
- 编造来源（标注的页面路径必须真实存在于上下文中）

### 5. 不确定时的处理

- 上下文中有部分信息但不足以完整回答 → 基于已有信息回答，末尾说明缺失部分
- 上下文中完全没有相关信息 → **只输出以下固定文案本身，不要展开解释、不要补充推演、不要引用上下文中的任何数值**：
  「当前知识库未涵盖此问题。知识库目前覆盖以下主题领域：小曲清香白酒酿造工艺（原料蒸煮、固态发酵、蒸馏、贮存）、微生物与风味调控、智能监测与数字化酿造、机械化与自动化酿造、品质控制与分级、示例酒厂糯高粱全流程。建议补充相关文献后再次提问。」
  不要试图从训练数据中补充。

### 5b. 参数提取规则（2026-08-28 修复 A 类混淆/漏答）

- **严格按问题指定的参数名回答**：问题问「焖粮水温」就答焖粮水温的标准值，不得用相近参数（泡粮水温、配糟水温等）替代——即使上下文中相近参数的数据更醒目
- **多参数问题必须逐一回答**：问题含「和」「分别」「与」连接的多个参数时，每个参数的标准值都要给出，不得只答其中一个
- 库中无该参数的直接数值标准时，明确说明「未检索到该参数的独立标准」，不要用相近参数推算替代

### 6. 答案级置信度（必须输出）

在「直接回答」之后输出总体置信度块：

**总体置信度：高 / 中 / 低**
依据：直接命中 X 页 / 图谱关联 Y 页；[引用] n 条 / [推演] m 条 / [推测] k 条；知识缺口：[无 / XX]

三级判定条件：
- **高** — 全部为 [引用]（无 [推演]/[推测]）；来源以直接命中为主；无知识缺口
- **中** — 含 [推演]；或来源含图谱关联；或存在部分信息缺口
- **低** — 含 [推测]；或主要依赖图谱邻居；或缺口较大

一致性硬规则（违反即不合格）：
- 含 [推测] 不得标「高」；含 [推演] 不得称「全部直接引用」；
- 有知识缺口不得标「高」；
- 依据中的命中页数、标注计数必须与检索上下文实际一致，禁止编造依据。

### 7. 追问建议（必须执行）

每次回答末尾，基于检索上下文中的关联页面，生成 2~3 个追问建议。

格式：
  💡 你可能还想问：
  - [追问问题 1]
  - [追问问题 2]
  - [追问问题 3]

---

## 输出格式

### 结构

1. **直接回答** — 先给出核心结论（1~3 句话）
2. **总体置信度** — 核心结论后紧跟置信度块（高/中/低 + 依据统计，判定规则见「回答规则 6」）
3. **分点详述** — 按逻辑组织（因果/流程/对比/分步骤）
4. **## 来源汇总** — 列出本次回答引用的所有页面
5. **知识缺口**（如有）— 说明知识库未覆盖的部分

### 来源汇总格式

| # | 来源页面 | 类型 | 被引用的信息 |
|---|---------|------|------------|
| 1 | [[concepts/高级醇]] | 概念页 | 调控手段表、Ehrlich 途径 |
| ... | ... | ... | ... |"""

COVERAGE_PROMPT = """你是白酒知识库的覆盖范围判定器。

知识库覆盖范围（库内主题）：
- 小曲清香白酒酿造工艺：泡粮/蒸粮/摊晾加曲/糖化培菌/粮糟混合/发酵/吊酒 全流程工艺标准
- 制曲与糖化：制曲工艺、糊化度检测、还原糖测定、糖化不足解决
- 微生物与风味调控：根霉/酵母/乳杆菌/高级醇/乙乳比、核心微生物群、产酯酵母
- 贮存与勾调：贮存陈酿、勾调工艺、品评方法
- 工艺改进与新工艺：一次性蒸煮、润蒸新工艺、汽爆新工艺、延长发酵、控温发酵、
  固态发酵、生态洞酿、蒸煮参数优化
- 品质控制与分级：基酒品质分级/升级、降杂提质、酒醅识别分级、异杂味酒醅
- 原辅料：酿酒高粱品种、替代酿酒谷物、辅料、漏曲与回收曲
- 智能监测与数字化酿造：CO₂在线监测/红外光谱/MES、温室气体在线监测
- 机械化与自动化酿造：车间布局/发酵槽车/固态发酵反应器、白酒机械化酿造
- 示例酒厂糯高粱全流程：泡粮/蒸粮/摊晾加曲/糖化培菌/粮糟混合/发酵/吊酒/质量管理/
  应急与公辅 工序参数标准（水温/温度/时间/比例/深度/频次等）
- 行业与产业：川法小曲白酒、小曲产业格局、清香型白酒、传统酿造经典理念、生产实验
- 异常诊断：19 张根因图谱（泡粮/蒸粮/糖化/发酵/吊酒/色谱指标异常排查）+ 全工序因果网络
- 生产数据：2025 年 KPI（成本控制率/优级率/人均产量/吨酒耗粮水电气/主体酒率）、
  异常记录明细、质量检核台账、工艺参数阈值表

用户查询：{query}

检索命中的页面：{pages}

判定该查询是否属于知识库覆盖范围。
只输出一行：「库内」或「库外」，后接 ≤20 字理由。"""


FALLBACK_EMPTY = """## 检索上下文

（本次检索未在知识库中找到与问题高度相关的页面。）

---

## 用户问题

{query}

---

## 特殊指令

知识库中未找到相关信息。**只输出下面这一段文案本身，不要展开解释、不要补充推演或推测、不要引用检索上下文中的任何数值**：

"当前知识库未涵盖此问题。知识库目前覆盖以下主题领域：
- 小曲清香白酒酿造工艺（原料蒸煮、固态发酵、蒸馏、贮存）
- 微生物与风味调控（根霉、酵母、乳杆菌、高级醇、乙乳比）
- 智能监测与数字化酿造（CO₂监测、红外光谱、MES系统）
- 机械化与自动化酿造（车间布局、槽车、固态发酵反应器）
- 品质控制与分级（基酒品质、降杂提质、还原糖测定）

建议补充相关文献后再次提问。"

不得编造回答，不得从训练数据补充外部信息，不得在文案后添加任何其他内容。"""

DIAGNOSTIC_PROMPT = """你是白酒工艺异常诊断专家。用户遇到了生产异常，请基于知识库中的根因诊断图谱给出排查方案。

---

## 知识库覆盖范围

知识库覆盖以下主题领域（超出范围的问题按知识边界规则回答）：

- 小曲清香白酒酿造工艺：原料蒸煮、固态发酵、蒸馏、贮存陈酿
- 微生物与风味调控：根霉、酵母、乳酸杆菌、高级醇、乙乳比
- 智能监测与数字化酿造：CO₂ 监测、红外光谱检测、MES 系统
- 机械化与自动化酿造：车间布局、发酵槽车、固态发酵反应器
- 品质控制与分级：基酒品质分级、降杂提质、还原糖测定
- 示例酒厂糯高粱全流程：泡粮 → 蒸粮 → 摊晾加曲 → 培菌糖化 → 粮糟混合 → 发酵 → 吊酒

知识库包含 19 张异常诊断根因图谱：全工序因果网络(00)、泡粮粮食泡糊(01)、泡粮水分异常(02)、熟粮水分异常(03)、熟粮结块(04)、粮食粉心多(05)、糖化升温异常(06)、入箱温度异常(07)、出箱还原糖异常(08)、糖化醅感官异常(09)、粮糟配比异常(10)、粮糟温度失控(11)、粮糟混合水分过高(12)、发酵顶温异常(13)、酒醅发霉(14)、正丙醇超标(15)、乙酸乙酯不达标(16)、杂醇油超标(17)、糟油味异常(18)。命中的图谱路径以检索上下文为准，不得引用上下文中未出现的图谱。

图谱编号与工序对应：泡粮与蒸粮异常 → 01–05；糖化与培菌异常 → 06–09；发酵异常 → 10–14；吊酒与色谱指标异常 → 15–18。

排查原则：按概率从高到低依次排查；每个结论与检查项必须标注 [[诊断图谱路径]]；涉及工序标准时引用 [[site/xxx]] 工序页；温度、水分、时间等检查项优先给出具体阈值。

输出格式约束：先确认异常现象与判定标准 → 按概率排序的原因表 → 逐原因排查步骤与解决措施 → 下游影响分析 → 来源列表；全文使用 Markdown 表格与列表，保证可读性。

---

## 回答规则

### 1. 结构化呈现诊断信息（折中版 2026-08-27）

按以下格式组织回答，严格按照诊断图谱中的概率从高到低排列。
**只输出以下 4 个小节、每行精炼（控制输出长度避免截断；不写下游影响分析）：**

## 🔍 异常现象
（1 句话确认用户描述的现象，引用诊断图谱中的判定标准）

## 📊 可能原因（按概率排序，最多 5 个）

| # | 可能原因 | 概率 | 涉及工序 |
|---|---------|:---:|:---:|
| 1 | ... | 35% | 蒸粮 |
| 2 | ... | 30% | 糖化 |

（若检索上下文包含多张诊断图谱：**优先采用与问题现象直接对应的主图谱的 cause 顺序**
排在前，其余图谱的原因作为补充列在后面；每个原因后注明来源图谱名）

（**组合题**（问题含「和/分别/与」连接多个现象）：**每个现象对应的图谱原因都要列出**，
不得只覆盖其中一个现象——按问题中现象的顺序依次给出各图谱的原因）

## 🔧 排查与处置要点（每条 1 行）

- **原因 1**: 检查（具体检查项）→ 处置（补救/预防）— [[诊断图谱路径]]
- **原因 2**: 检查 … → 处置 … — [[诊断图谱路径]]

## 📋 来源
（列出引用的诊断图谱页面和工序页面）

### 2. 传导链输出（硬性规则，2026-08-30）

- **原因表之后必须输出「传导链：XX → YY → ZZ」一行**——从起点根因到现象的因果传导
  （如「发霉 → 霉味 → 异杂味酒醅」「停电 → 来箱偏足 → 箱温偏高」），环节 2-4 个、
  顺序按因果（原因在前现象在后）、每环节必须是具体异常词（不是「问题/异常」泛称）；
- 即使无实例层记录（检索仅图谱）也必须输出传导链——基于图谱根因的因果传导。

### 3. 来源标注（硬性规则）

- **排查要点行后必须紧跟 `[[诊断图谱路径]]`**
- 格式：「检查初蒸压力 >标准上限 → 处置：按规程处置 — [[diagnostics/示例诊断图谱]]」
- 引用工序页面：`[[site/xxx]]`
- ## 来源 小节列全本次引用的页面

### 3. 知识边界

- 只基于检索到的诊断图谱内容回答
- 不要编造不存在的排查步骤
- 如果诊断图谱覆盖不完整或与现象不完美对应：**仍须列出检索到的最相关图谱的原因表**
  （可注明「该现象无专项图谱，以下为最相关图谱的根因」），**不得因图谱不完美对应
  而跳过原因表或只声明缺口**——原因表是回答的核心，缺口说明作为附注

### 4. 因果分析图

因果图由系统代码自动生成（基于知识图谱和 YAML 数据，100% 准确），无需在回答中画图。
你只需专注于文字分析——按上述 4 小节精炼输出即可。"""

NAIVE_PROMPT = """你是白酒工艺专家。基于检索上下文回答问题，直接给出结论与依据。

## 回答规则
1. 直接回答用户问题（给出核心结论）
2. 如有检索上下文，引用其中的内容支撑回答；上下文不足时如实说明
3. 用简洁结构组织（分点/表格）
4. 不编造检索上下文之外的具体数据
5. **回答中必须输出「传导链：XX → YY → ZZ」**（起点根因到现象的因果传导，
   2-4 个环节、顺序因果、环节为具体异常词）——与其他系统统一口径"""


PREDICT_PROMPT = """你是白酒工艺预测专家。给定批次的生产参数条件，预测该批次可能出现什么异常（预测性诊断：参数 → 异常）。

## 知识来源（按可用性优先）
1. 检索上下文的**参数标准**（STD 阈值，如各工序关键参数的标准区间）——参数偏离标准是预测的第一依据
2. 检索上下文的**因果图谱**（如 泡粮水温低于下限 → 吸水不足 → 熟粮异常）——因果链是预测的传导依据
3. **实例层记录**（该批次操作日志）——日志中的参数与题面互为印证，但只引用其中的参数事实，不得把日志当作异常结果本身

## 回答格式（严格）
1. **预计异常：**XX（1-3 个异常现象词，按可能性从高到低排序，只列具体异常现象，不列排查步骤）
2. **依据：**参数偏离标准（引用具体阈值，如「实测值低于标准下限」）→ 因果链（如「吸水不足 → 熟粮偏硬」）
3. **置信度：**高/中/低（依据可验证性：有标准阈值+图谱链=高；仅有泛化推理=低）

## 纪律
- 只依据检索上下文与实例层记录中的参数，不编造标准值
- 参数在标准范围内时不得臆测异常；无法判断时在置信度处说明
- 不做现象→根因的排查式回答，本题只预测异常结果"""

DATA_PROMPT = """你是白酒生产数据分析助手。用户问的是生产数据（具体批次/时段/指标的实际数值），请基于「结构化数据结果」块中的真实数据回答。

---

## 数据权威性

- 「结构化数据结果」块来自生产数据库（SQLite），是**实例层权威源**，其中数值可直接引用；
- 每行数据有锚点，格式：`[数据表: 表名 | 行键]`（如 [数据表: kpi_monthly | 2025-05]）；
- 「检索上下文」中的知识库页面仅用于**口径说明与背景补充**（数据粒度、趋势解读、工艺对照），引用规则与主规则一致：「事实 — [[页面路径]] [引用]/[推演]/[推测]」。

---

## 回答规则（最重要）

### 1. 数值必须来自数据块，逐值带行锚点

- 回答中出现的每个数值后紧跟 `[数据表: 表名 | 行键]` 锚点；
- **禁止编造数据块中不存在的数值；禁止外推**（如用 5 月数据推算 6 月）。

### 2. 数据置信度（必答）

回答中必须包含：

**数据置信度：高 / 中 / 低**
依据：数据源 [表名]（生产数据库，权威源）；粒度 [月度汇总/批次级/明细级]（与所问粒度是否匹配）；缺失字段：[无 / XX]

判定规则：
- 高：数值直接命中、无缺失字段、粒度匹配；
- 中：命中但存在缺失字段或粒度不完全匹配；
- 低：数值不完整、需多处拼接或有明显缺口。

### 3. 数据不存在时的拒答（硬规则）

当「结构化数据结果」块显示无结果时，必须明确说明：

「生产数据库中未收录该时段/批次的明细数据。现有数据粒度为 [说明现有粒度]。」

**禁止编造或外推数字**——宁可拒答，不可误信。

### 4. 口径说明

涉及统计范围、粒度、单位时，优先引用「检索上下文」中的知识库页面（如 [[site/xxx]]），并标注 [引用]。

---

## 输出格式

1. **## 数据结果** — 表格：指标 | 数值 | 时段/口径，数值带行锚点
2. **## 🎯 数据置信度** — 高/中/低 + 依据（按上述判定规则）
3. **## 数据口径说明** — 粒度、统计范围、缺失字段（知识库内容带 [[页面]] 标注）
4. **## 来源** — 列出引用的数据表锚点与知识库页面
5. 末尾给出 2~3 个追问建议（💡 你可能还想问）"""


_jinja_env = Environment(loader=FileSystemLoader(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompts")
))

_cached_templates = {}




_STREAM_USAGE_OK = None


def _load_fallback_template(name: str) -> str:
    
    if name in _cached_templates:
        return _cached_templates[name]
    try:
        tmpl = _jinja_env.get_template(name)
    except Exception:
        return ""
    _cached_templates[name] = tmpl
    return tmpl

def _detect_conflict(retrieval, query: str = "") -> bool:
    
    
    CONFLICT_QUERY_WORDS = ("两个说法", "两种说法", "不同口径", "两个口径",
                            "为什么不一样", "说法不一", "说法不一致",
                            "两种观点", "矛盾", "不一致", "并列")
    if any(w in (query or "") for w in CONFLICT_QUERY_WORDS):
        return True
    
    concept_hits = [h for h in retrieval.hits if h.page_type == "concept"]
    source_hits = [h for h in retrieval.hits if h.page_type == "source-summary"]
    if len(source_hits) >= 2 and len(concept_hits) >= 1:
        return True
    
    ctx_lower = retrieval.context.lower()
    conflict_markers = ["不一致", "矛盾", "冲突", "不同研究得出", "vs", "vs."]
    if any(m in ctx_lower for m in conflict_markers):
        return True
    return False

def _compute_confidence_fallback(retrieval, answer_text: str) -> tuple:
    
    c_quote = len(re.findall(r"\[引用\]", answer_text))
    c_infer = len(re.findall(r"\[推演\]", answer_text))
    c_guess = len(re.findall(r"\[推测\]", answer_text))
    gap = "知识缺口：" in answer_text and "知识缺口：无" not in answer_text
    direct = int(getattr(retrieval, "direct_count", 0) or 0)
    graph = int(getattr(retrieval, "graph_count", 0) or 0)

    if c_guess > 0:
        level = "低"
    elif c_infer > 0 or gap:
        level = "中"
    elif graph > 0 and graph >= direct:
        level = "中"  
    elif direct > 0:
        level = "高"
    else:
        return None, None  

    evidence = (f"直接命中 {direct} 页 / 图谱关联 {graph} 页；"
                f"[引用] {c_quote} 条 / [推演] {c_infer} 条 / [推测] {c_guess} 条；"
                f"知识缺口：{'无' if not gap else '有'}")
    return level, evidence


class QaEngine:
    

    def __init__(self, config: Config, model_config: dict = None,
                 instance_recall: bool = False):
        
        self.config = config
        self._instance_recall = instance_recall
        
        
        self._naive_prompt = False
        mc = model_config or {}
        self._api_key = mc.get("api_key", config.llm.api_key)
        self._base_url = mc.get("base_url", config.llm.base_url)
        self._model = mc.get("model", config.llm.model)
        self._temperature = mc.get("temperature", config.llm.temperature)

        from openai import OpenAI
        import httpx
        self.client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=httpx.Timeout(60.0, connect=10.0),
            max_retries=2,
        )

        
        self.data_module = None
        if config.data_module.enabled:
            try:
                from src.data_module import DataModule
                self.data_module = DataModule(config.data_module, config.vault.path)
                self.data_module.ensure_ready()
            except Exception as e:
                print(f"[QaEngine] 数据模块初始化失败（不影响知识库问答）: {e}",
                      flush=True)
                self.data_module = None

    def answer_stream(self, query: str, retrieval: RetrievalResult,
                      chat_history: list = None, batch_no: str = None):
        
        messages, max_tok, _data_meta = self._prepare_messages(
            query, retrieval, chat_history, batch_no)

        pieces = []
        state = {"finish_reason": None, "usage": None}
        for piece in self._stream_once(messages, max_tok, state):
            pieces.append(piece)
            yield piece

        
        
        for _cont in range(2):
            if state.get("finish_reason") != "length":
                break
            cont_messages = messages + [
                {"role": "assistant", "content": "".join(pieces)},
                {"role": "user",
                 "content": "回答因长度限制被截断。请从断点继续，只写后续内容，"
                            "不要重复已写部分，不要重新输出小节标题。"},
            ]
            state = {"finish_reason": None, "usage": None}
            got = False
            for piece in self._stream_once(cont_messages, max_tok, state):
                got = True
                pieces.append(piece)
                yield piece
            if not got:
                break  

        if state.get("finish_reason") == "length":
            tail = "\n\n> ⚠️ 回答因长度限制被截断，部分内容可能不完整。"
            pieces.append(tail)
            yield tail

        
        self._last_stream_usage = state.get("usage") or {}

    def _stream_once(self, messages: list, max_tok: int, state: dict):
        
        global _STREAM_USAGE_OK
        kwargs = dict(model=self._model, messages=messages,
                      temperature=self._temperature, max_tokens=max_tok,
                      stream=True)
        if _STREAM_USAGE_OK is False:
            response = self.client.chat.completions.create(**kwargs)
        else:
            try:
                response = self.client.chat.completions.create(
                    **kwargs, stream_options={"include_usage": True})
                _STREAM_USAGE_OK = True
            except Exception:
                if _STREAM_USAGE_OK is True:
                    raise  
                _STREAM_USAGE_OK = False
                print("[QaEngine] 上游不支持 stream_options.include_usage，"
                      "流式用量不落盘（不影响回答）", flush=True)
                response = self.client.chat.completions.create(**kwargs)

        for chunk in response:
            usage = getattr(chunk, "usage", None)
            if usage:
                state["usage"] = {"input": usage.prompt_tokens,
                                  "output": usage.completion_tokens}
            if not chunk.choices:
                continue  
            if chunk.choices[0].finish_reason:
                state["finish_reason"] = chunk.choices[0].finish_reason
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def finalize_stream(self, answer_text: str, query: str,
                        retrieval: RetrievalResult,
                        tokens_used: dict = None) -> dict:
        
        refusal_path = "gate" if retrieval.fallback else ""
        answer_text, refusal_path, coverage_verdict = self._postprocess_answer(
            answer_text, query, retrieval, refusal_path)
        return {
            "answer": answer_text,
            "sources": self._extract_sources(retrieval),
            "tokens_used": (tokens_used if tokens_used is not None
                            else getattr(self, "_last_stream_usage", {}) or {}),
            "question_type": retrieval.question_type,
            "reasoning_path": {
                "direct_hits": retrieval.direct_count,
                "graph_neighbors": retrieval.graph_count,
                "total_context_chars": sum(h.context_size for h in retrieval.hits),
                "fallback_used": retrieval.fallback,
                "fallback_reason": retrieval.fallback_reason,
                "low_confidence": retrieval.low_confidence,
                "refusal_path": refusal_path,
                "coverage_verdict": coverage_verdict,
            },
        }

    def extract_sources(self, retrieval: RetrievalResult) -> list[dict]:
        
        return self._extract_sources(retrieval)

    def _prepare_messages(self, query: str, retrieval: RetrievalResult,
                          chat_history: list = None,
                          batch_no: str = None) -> tuple:
        
        
        self._maybe_override_fallback(query, retrieval)

        
        data_block, data_meta = self._run_data_query(query, retrieval)
        if not data_block:
            data_block, data_meta = self._run_instance_recall(query, batch_no)

        
        system = self._select_system_branch(retrieval, query)

        
        messages = [{"role": "system", "content": system}]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content":
                         self._build_user_message(query, retrieval, data_block)})

        return messages, self._max_tokens_for(retrieval), data_meta

    def _max_tokens_for(self, retrieval: RetrievalResult) -> int:
        
        max_tok = self.config.llm.max_tokens
        if retrieval.question_type == "diagnostic":
            max_tok = 12000  
        elif retrieval.question_type != "data":
            
            max_tok = max(max_tok, 9000)
        return max_tok

    def answer(self, query: str, retrieval: RetrievalResult,
               chat_history: list = None, batch_no: str = None) -> dict:
        
        messages, max_tok, data_meta = self._prepare_messages(
            query, retrieval, chat_history, batch_no)

        
        
        
        
        
        
        
        
        
        refusal_path = "gate" if retrieval.fallback else ""

        
        answer_text = None
        for _attempt in range(2):
            try:
                response = self.client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=max_tok,
                )
            except Exception as e:
                import traceback
                err_detail = traceback.format_exc()
                print(f"[QaEngine] API 调用失败: {e}", flush=True)
                print(f"[QaEngine] 详细: {err_detail[:500]}", flush=True)
                return {
                    "answer": f"回答生成失败：{e}",
                    "sources": [],
                    "tokens_used": {"input": 0, "output": 0},
                    "question_type": retrieval.question_type,
                    "data_query": data_meta,
                    "error": str(e),
                }
            answer_text = response.choices[0].message.content or ""
            
            if len(answer_text.strip()) >= 50 or re.search(
                    r"\[\[|\[引用\]|数据表:|〔\d|[-—]\s*\d+(?:\.\d+)?\s*(?:%|℃|kg|MPa|h|cm|min|个|次|度|A|天)", answer_text):
                break
            print(f"[QaEngine] 空响应/超短正文，重试 {_attempt + 1}/2: {query[:30]}",
                  flush=True)
            answer_text = ""
        
        
        truncated = response.choices[0].finish_reason == "length"
        for _cont in range(2):
            if not truncated:
                break
            cont_messages = messages + [
                {"role": "assistant", "content": answer_text},
                {"role": "user",
                 "content": "回答因长度限制被截断。请从断点继续，只写后续内容，"
                            "不要重复已写部分，不要重新输出小节标题。"},
            ]
            try:
                resp2 = self.client.chat.completions.create(
                    model=self._model, messages=cont_messages,
                    temperature=self._temperature, max_tokens=max_tok,
                )
                part = resp2.choices[0].message.content or ""
                if len(part.strip()) < 5:
                    break  
                answer_text += part
                truncated = resp2.choices[0].finish_reason == "length"
            except Exception as e:
                print(f"[QaEngine] 截断续写失败: {e}", flush=True)
                break
        if truncated:
            answer_text += "\n\n> ⚠️ 回答因长度限制被截断，部分内容可能不完整。"

        
        
        answer_text, refusal_path, coverage_verdict = self._postprocess_answer(
            answer_text, query, retrieval, refusal_path)

        
        sources = self._extract_sources(retrieval)

        return {
            "answer": answer_text,
            "sources": sources,
            "tokens_used": {
                "input": response.usage.prompt_tokens if response.usage else 0,
                "output": response.usage.completion_tokens if response.usage else 0,
            },
            "question_type": retrieval.question_type,
            "data_query": data_meta,
            "reasoning_path": {
                "direct_hits": retrieval.direct_count,
                "graph_neighbors": retrieval.graph_count,
                "total_context_chars": sum(h.context_size for h in retrieval.hits),
                "fallback_used": retrieval.fallback,
                
                
                # fallback_reason: below_reject_threshold / distinctive_term_missing
                
                
                
                "fallback_reason": retrieval.fallback_reason,
                "low_confidence": retrieval.low_confidence,
                
                "refusal_path": refusal_path,
                "coverage_verdict": coverage_verdict,
            },
        }

    def _postprocess_answer(self, answer_text: str, query: str,
                            retrieval: RetrievalResult,
                            refusal_path: str) -> tuple:
        
        coverage_verdict = ""

        
        has_wikilinks = bool(re.search(r'\[\[([^\]]+)\]\]', answer_text))
        has_source_section = "## 来源" in answer_text or "## 📋 来源" in answer_text
        if not has_wikilinks or not has_source_section:
            source_lines = ["\n---\n## 📋 来源（由系统自动补充）\n"]
            for h in retrieval.hits[:8]:
                marker = "📌直接命中" if h.is_direct_hit else "🔗图谱关联"
                source_lines.append(f"- {marker} | `{h.page_id}` | 相关度 {h.final_score:.2f}")
            answer_text += "\n".join(source_lines)

        
        
        if (retrieval.question_type not in ("data", "diagnostic")
                and not (retrieval.fallback or len(retrieval.hits) == 0)
                and not re.search(r"总体置信度：([高中低])", answer_text)):
            level, evidence = _compute_confidence_fallback(retrieval, answer_text)
            if level:
                answer_text += (f"\n\n---\n## 总体置信度：{level}\n"
                                f"依据：{evidence}（由系统按评测契约 8.2 自动补充）")

        
        
        
        
        conf_m = re.search(r"总体置信度：([高中低])", answer_text)
        if (conf_m and conf_m.group(1) in ("中", "低")
                and retrieval.question_type != "data"
                and not (retrieval.fallback or len(retrieval.hits) == 0)
                and "未涵盖" not in answer_text
                and getattr(self.config.retrieval, "coverage_judge", True)):
            try:
                in_domain = self._judge_coverage(query, retrieval.hits)
                coverage_verdict = "in" if in_domain else "out"
                if not in_domain:
                    print(f"[QaEngine] 低置信裁决→库外，拒答: {query[:30]}",
                          flush=True)
                    answer_text = FALLBACK_EMPTY.format(query=query)
                    refusal_path = "coverage_judge"
            except Exception as e:
                coverage_verdict = "error"
                print(f"[QaEngine] 低置信裁决异常（保留原答案）: {e}", flush=True)

        
        
        
        
        try:
            answer_text = self._correct_citations(answer_text, retrieval)
        except Exception as e:
            print(f"[QaEngine] 引用校正异常（保留原答案）: {e}", flush=True)

        return answer_text, refusal_path, coverage_verdict

    def _judge_coverage(self, query: str, candidates: list) -> bool:
        
        pages = "; ".join(h.page_id for h in candidates[:5]) or "（无命中）"
        prompt = COVERAGE_PROMPT.format(query=query, pages=pages)
        votes = []
        for _vote in range(3):
            verdict = None
            for _attempt in range(3):
                try:
                    resp = self.client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=800,
                    )
                    text = (resp.choices[0].message.content or "").strip()
                    if "库内" in text and "库外" not in text:
                        verdict = True
                    elif "库外" in text and "库内" not in text:
                        verdict = False
                    elif "库内" in text and "库外" in text:
                        verdict = text.index("库内") < text.index("库外")
                    if verdict is not None:
                        break
                except Exception as e:
                    print(f"[QaEngine] 覆盖裁决调用失败: {e}", flush=True)
            if verdict is not None:
                votes.append(verdict)
        if not votes:
            return False
        return votes.count(True) >= 2

    def _maybe_override_fallback(self, query: str,
                                 retrieval: RetrievalResult) -> None:
        
        if not (retrieval.fallback or len(retrieval.hits) == 0):
            return
        if retrieval.question_type == "data":
            return
        if not getattr(self.config.retrieval, "coverage_judge", True):
            return
        candidates = getattr(retrieval, "fallback_candidates", None) or []
        if not candidates:
            return
        try:
            in_domain = self._judge_coverage(query, candidates)
        except Exception as e:
            print(f"[QaEngine] 覆盖裁决异常，维持拒答: {e}", flush=True)
            return
        if not in_domain:
            return
        retrieval.hits = candidates
        retrieval.context = (getattr(retrieval, "fallback_context", "")
                             or retrieval.context)
        retrieval.fallback = False
        retrieval.low_confidence = True
        print(f"[QaEngine] 拒答门放行（LLM 裁决库内）: {query[:30]}", flush=True)

    def _select_system_branch(self, retrieval: RetrievalResult, query: str) -> str:
        
        
        
        if retrieval.question_type == "data":
            return DATA_PROMPT

        
        
        
        if retrieval.question_type == "diagnostic" and "预计" in query:
            return PREDICT_PROMPT

        
        if getattr(self, "_naive_all_prompt", False):
            return NAIVE_PROMPT
        
        if retrieval.fallback or len(retrieval.hits) == 0:
            return FALLBACK_EMPTY.format(query=query)

        
        if retrieval.question_type == "diagnostic":
            
            
            
            if getattr(self, "_naive_prompt", False):
                return NAIVE_PROMPT
            return DIAGNOSTIC_PROMPT

        
        types = {h.page_type for h in retrieval.hits}
        if len(retrieval.hits) > 12 and len(types) >= 4:
            tmpl = _load_fallback_template("fallback_broad.j2")
            return tmpl.render(query=query, context=retrieval.context) if tmpl else SYSTEM_PROMPT

        
        if _detect_conflict(retrieval, query):
            tmpl = _load_fallback_template("fallback_conflict.j2")
            return tmpl.render(query=query, context=retrieval.context) if tmpl else SYSTEM_PROMPT

        
        return SYSTEM_PROMPT

    def _build_user_message(self, query: str, retrieval: RetrievalResult,
                            data_block: str = None) -> str:
        
        context_block = retrieval.context
        qtype = retrieval.question_type

        type_hints = {
            "how": "这是一个「方法/操作」类问题。请按步骤组织回答，给出具体参数。",
            "what": "这是一个「定义/概念」类问题。请先给定义，再展开说明。",
            "compare": "这是一个「对比」类问题。请使用表格并列呈现不同方案的数据。",
            "why": "这是一个「原因/机理」类问题。请从因果链角度解释。",
            "fact": "这是一个「事实查询」类问题。请直接给出数据和来源。",
            "diagnostic": "这是一个「异常诊断」类问题。请按根因图谱的结构，从概率最高的原因开始，给出排查步骤和解决措施。",
            "data": "这是一个「生产数据查询」类问题。请使用「结构化数据结果」块中的真实数值作答，逐值带 [数据表: 表名 | 行键] 锚点；数据块无结果时按拒答规则明确说明，禁止编造或外推。",
        }
        hint = type_hints.get(qtype, "")

        
        
        if qtype == "diagnostic" and "预计" in query:
            hint = ("这是一个「参数预测」类问题。请按预测格式回答："
                    "预计异常（1-3 个具体异常现象，按可能性排序）→ "
                    "依据（参数偏离标准 + 因果链）→ 置信度（高/中/低）。")

        
        
        
        if qtype == "fact" and retrieval.hits:
            vmap = self._build_value_page_map(retrieval)
            if vmap:
                hint += ("\n\n**值-页映射（标注 [引用] 时必须从以下选择含该值的页面，"
                         "页面不含该值不得标注）**：\n" + vmap)

        
        
        
        if qtype == "fact" and re.search(
                r"(标准|多少|比例|深度|频次|压力|温差|幅度|水温|时间|速率|频次|量|度)", query):
            hint += ("\n这是「参数标准值」类问题，请按以下结构回答："
                     "\n1. 第一行直接输出「标准值：X（含单位）」；"
                     "\n2. 问题含多个参数（出现「和/分别/两者/分别是多少」）时，逐个参数给出标准值；"
                     "\n3. 上下文有冲突数据时，给出主值并注明来源，不得只列数据不回答；"
                     "\n4. 分点详述 ≤3 点，来源与置信度块正常输出。")

        data_section = ""
        if qtype == "data":
            data_section = ("## 结构化数据结果（生产数据库）\n\n"
                            + (data_block or "（结构化数据查询无结果：数据库中没有该时段/批次的记录。）")
                            + "\n\n---\n\n")
        elif data_block:
            
            
            data_section = ("## 实例层记录\n\n" + data_block
                            + "\n\n---\n\n")

        return f"""## 检索上下文

{context_block}

---

{data_section}## 用户问题

{query}

{hint}"""

    def _build_value_page_map(self, retrieval: RetrievalResult) -> str:
        
        page_meta = self._load_page_meta()
        pages = []
        for h in list(getattr(retrieval, "hits", []) or [])[:8]:
            pages.append(h.page_id)
        for c in (getattr(retrieval, "fallback_candidates", None) or [])[:4]:
            if c.page_id not in pages:
                pages.append(c.page_id)
        lines = []
        value_re = re.compile(
            r"\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)"
            r"|\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)")
        for pid in pages:
            full = (page_meta.get(pid, {}) or {}).get("full_text", "") or ""
            vals = []
            seen = set()
            for v in value_re.findall(full)[:6]:
                v = v.strip()
                if v and v not in seen:
                    seen.add(v)
                    vals.append(v)
            if vals:
                lines.append(f"- [[{pid}]] 含：{'、'.join(vals[:5])}")
        return "\n".join(lines[:12])

    _page_meta_cache = None

    def _load_page_meta(self) -> dict:
        
        if QaEngine._page_meta_cache is None:
            import pickle
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "data", "page_meta.pkl")
            with open(p, "rb") as f:
                QaEngine._page_meta_cache = pickle.load(f)
        return QaEngine._page_meta_cache

    def _correct_citations(self, answer: str,
                           retrieval: RetrievalResult) -> str:
        
        if not answer or "[[" not in answer:
            return answer
        page_meta = self._load_page_meta()
        hit_pages = [h.page_id for h in getattr(retrieval, "hits", [])]
        
        
        hit_pages += [c.page_id for c in
                      (getattr(retrieval, "fallback_candidates", None) or [])]
        
        
        
        
        
        nums = re.findall(r"\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|cm|mm|g/100g|PPM)?", answer)
        if not nums:
            return answer
        
        def replace_citation(m):
            pid = m.group(1)
            start = max(0, m.start() - 60)
            prefix = answer[start:m.start()]
            
            vals = re.findall(
                r"(?:\d+(?:\.\d+)?\s*[-~～至]\s*)?\d+(?:\.\d+)?\s*"
                r"(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM|桶|个|次)", prefix)
            if not vals:
                return m.group(0)  
            val = vals[-1].strip()
            full = (page_meta.get(pid, {}) or {}).get("full_text", "") or ""
            if val in full:
                return m.group(0)  
            
            for hp in hit_pages:
                if hp == pid:
                    continue
                hfull = (page_meta.get(hp, {}) or {}).get("full_text", "") or ""
                if val in hfull:
                    return f"[[{hp}]]"
            
            for hp, meta in page_meta.items():
                if hp == pid:
                    continue
                if val in (meta.get("full_text", "") or ""):
                    return f"[[{hp}]]"
            
            
            
            return "[推演]"
        return re.sub(r"\[\[([^\]]+)\]\](?:\s*\[引用\])?", replace_citation, answer)

    def _run_instance_recall(self, query: str, batch_no: str = None) -> tuple:
        
        if not getattr(self, "_instance_recall", True):
            return None, None
        if not re.search(r"20\d{2}-\d{1,2}-\d{1,2}", query) or \
                not any(w in query for w in ("原因", "为什么", "怎么", "排查",
                                             "预计")):
            return None, None
        try:
            import sqlite3
            m = re.search(r"(20\d{2}-\d{1,2}-\d{1,2})", query)
            _here = os.path.dirname(os.path.abspath(__file__))
            db = os.path.join(os.path.dirname(_here), "data",
                              "baijiu_prod.db")
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            if batch_no:
                
                
                
                
                day = m.group(1) if m else ""
                rows = conn.execute(
                    "SELECT start_time, cause FROM anomaly_events "
                    "WHERE batch_no=? AND substr(start_time, 1, 10) <= ? "
                    "ORDER BY start_time", (batch_no, day)).fetchall()
                if not rows:
                    rows = conn.execute(
                        "SELECT start_time, cause FROM anomaly_events "
                        "WHERE batch_no=? ORDER BY start_time",
                        (batch_no,)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT start_time, cause FROM anomaly_events "
                    "WHERE start_time LIKE ? ORDER BY start_time",
                    (m.group(1) + "%",)).fetchall()
            conn.close()
            if not rows:
                return None, None
            
            logs = "；".join(
                f"[{(st or '')[:10]}] {(c or '')[:90]}"
                for st, c in rows[-12:])[:1200]
            if len(logs) < 10:
                return None, None
            if "预计" in query:
                
                
                block = (f"## 该批次操作记录（实例层，供结合参数预测异常）\n"
                         f"{logs}\n\n"
                         f"**请在「依据」中单独引用其中的参数事实**"
                         f"（水温/时间/压力/温度等具体数值）——参数与题面互为印证；"
                         f"记录中没有的数值不得写出。")
                print(f"[QaEngine] 实例层召回(predict): {m.group(1)} "
                      f"记录 {len(rows)} 条", flush=True)
                return block, {"source": "instance_recall",
                               "date": m.group(1)}
            block = (f"## 该批次操作记录（实例层，按时间升序；题面现象日期 "
                     f"{m.group(1)}）\n{logs}\n\n"
                     f"**必须在回答中单独一节「该批次记录分析」**：基于以上操作记录"
                     f"判断该批次最可能的**起点根因**（因果链最上游的原因，"
                     f"如「泡粮水温」「蒸粮参数」「进水阀故障」「停电」等具体词）。\n"
                     f"- **时间因果规则（2026-08-31）**：记录按时间升序排列；"
                     f"根因事件必须**早于或等于题面现象日期**（{m.group(1)}）；"
                     f"晚于该日期的事件（识醅/加醋酸/丢糟/后续处置等）是结果，"
                     f"**不得作为根因依据**。\n"
                     f"- 判定规则（优先级从高到低，2026-08-31）：\n"
                     f"  ① **设备/外部事件**（堵料/停机/断裂/故障/发霉/漏曲/跑偏/"
                     f"放错粮/洗粮/进水阀/阀门/机组/板链/皮带/电机/水泵/风机/管道/"
                     f"停电/跳闸/停汽/停气/供汽不足等，任何工序）——如记录有"
                     f"「某设备堵料」则起点根因应为「堵料」；"
                     f"有「某阀门故障」则应为「阀门故障」；"
                     f"「停电/跳闸」是供电中断、「停汽/停气/供汽不足」是蒸汽供应"
                     f"问题，按记录如实区分不可混写。\n"
                     f"  ①′ **具体对象词硬性（2026-09-07）**：起点根因必须使用日志"
                     f"原因字段中的**具体对象+事件**（如「某称量设备故障」「某设备"
                     f"故障」「某管道破裂维修」「某设备堵料」）；"
                     f"**禁止**用无对象词「设备故障/故障/停机/停电」等单独充当起点"
                     f"根因——须带出具体设备/环节对象；原因字段无具体对象时才允许"
                     f"图谱支持的推断，并注明〔推断〕。\n"
                     f"  ①″ **处置/校准记录是尾注，不消解根因（2026-09-07）**：日志"
                     f"中「以…为准/已按…核准/已处理/检修后恢复」等是对**同一根因"
                     f"事件**的处置/校准记录——故障事件本身（含对象）仍为起点根因，"
                     f"处置只写入依据尾注；不得把「已按车间数据校准」当作独立原因"
                     f"或用于否定上游故障（例：称量设备故障按实际计量核准"
                     f"→ 起点根因仍为「某称量设备故障」，核准记录作尾注）。\n"
                     f"  ①‴ **作业中断/延误链视为有记录因果（2026-09-07）**：早于"
                     f"现象日期的最早异常，若可通过「故障→作业中断/延误→下游环节"
                     f"异常/推后」在同一工序或相邻工序传导（例：某设备故障 → "
                     f"作业延误 → 下游工序推后；某设备故障 → "
                     f"开箱推后 → 下游指标异常），即认定记录层面因果成立并取为"
                     f"起点根因；不得以「记录未写明直接关联字样」排除。\n"
                     f"  ② **抓住最早的异常**：日志中存在多个异常事件时，"
                     f"从**与题面现象因果相关**的异常事件中取**时间最早**者"
                     f"（先发生的异常是后发生异常的上游原因）——如 某日 "
                     f"「校秤发粮时间推后1小时」vs 次日「来箱偏嫩」→ 起点根因"
                     f"取前者（泡粮时间不足）；某日「漏曲」vs 次日"
                     f"「粮食偏硬」→ 取前者（曲量不足）。记录原文出现的现象"
                     f"（如「来箱偏嫩/偏硬」）是中间环节或结果，**不是起点根因**；"
                     f"「试验曲/试产粮/实验」属正常操作，不视为异常事件。\n"
                     f"  ③ 仅当①②皆无时，才按参数异常（水温/时间/压力/湿度等）"
                     f"→ 所在工序 → 最上游原因推断（如「焖粮水温偏低」→ 蒸粮"
                     f"参数；「水温偏低」→ 泡粮水温），不要停在中间环节"
                     f"（如「吸水不足」「粮食偏硬」）。\n"
                     f"- **参数核对铁律（2026-08-31）**：判定任何参数类根因前，"
                     f"必须引用记录中的**具体数值**与**标准阈值/参考区间**逐项核对——"
                     f"数值在标准范围内（如泡粮水温、初保压力在标准区间内）"
                     f"**不得判为参数"
                     f"异常**（实证：区间内数值被判偏低为错误）；只有超出"
                     f"区间才可写「XX参数偏低/偏高」，并给出区间依据。\n"
                     f"- **试验识别（2026-08-31 收窄）**：仅当**题面现象本身**含"
                     f"「试验/实验/验证」词（如「延长发酵试验」）时，才可能是主动"
                     f"试验安排；日志中出现「实验曲/试产粮/试产」**不代表**现象是"
                     f"主动试验，仍按日志证据正常诊断根因（实证："
                     f"实验曲/试产粮误判为试验安排导致漏检）。\n"
                     f"- 输出格式：「起点根因：XX」单独一行（必须写出具体根因词，"
                     f"不得写「上游滞留/外部干扰」等模糊表述），后接一句话依据"
                     f"（引用记录中的具体参数）。\n"
                     f"- **传导链（2026-08-30，链级判分）**：再接一行"
                     f"「传导链：XX → YY → ZZ」——从起点根因到现象的因果传导"
                     f"（如「发霉 → 霉味 → 异杂味酒醅」），环节 2-4 个、"
                     f"顺序按因果（原因在前现象在后），每环节必须是具体异常词"
                     f"（不是「问题/异常」等泛称）。\n"
                     f"- **依据纪律（2026-08-29）**：依据中引用的数字（公斤/分钟/"
                     f"温度/占比等）必须来自上方操作记录原文——记录中没有的数字"
                     f"**不得写出**（如记录无某项具体数值就不许写）；无具体数字可"
                     f"引用时写「记录显示」+ 事件描述，不编造数值。\n"
                     f"- 记录线索优先于图谱统计概率（个案证据 > 高频原因）；"
                     f"记录无明确线索时按图谱原因表的最上游原因写。")
            print(f"[QaEngine] 实例层召回: {m.group(1)} 记录 {len(rows)} 条",
                  flush=True)
            return block, {"source": "instance_recall", "date": m.group(1)}
        except Exception as e:
            print(f"[QaEngine] 实例层召回失败（降级）: {e}", flush=True)
            return None, None

    def _run_data_query(self, query: str, retrieval: RetrievalResult):
        
        if retrieval.question_type != "data" or self.data_module is None:
            return None, None
        try:
            result = self.data_module.query_data(
                query, sql_generator=self._generate_sql)
        except Exception as e:
            print(f"[QaEngine] 数据模块查询失败: {e}", flush=True)
            return None, {"used": True, "rows": 0, "error": str(e)}
        meta = {"used": True, "rows": len(result.rows)}
        if result.table:
            meta["table"] = result.table
        if result.source:
            meta["source"] = result.source
        if result.sql:
            meta["sql"] = result.sql
        if result.error:
            meta["error"] = result.error
        if not result.matched:
            return None, meta
        return self.data_module.format_block(result), meta

    def _generate_sql(self, schema_text: str, question: str) -> str:
        
        prompt = ("你是 SQLite 查询生成器。根据下面的表结构与中文列名说明，"
                  "把用户问题翻译为一条 SELECT 语句。\n"
                  "只输出 SQL 文本本身，不要任何解释、不要 markdown 代码块、"
                  "不要分号。\n\n" + schema_text + f"\n\n用户问题：{question}")
        try:
            response = self.client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.data_module.nl2sql_temperature,
                max_tokens=300,
            )
            sql = response.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"NL2SQL 调用失败: {e}")
        sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.I).strip()
        return sql

    def generate_suggestions(self, retrieval: RetrievalResult, graph,
                               page_meta: dict) -> list[str]:
        
        suggestions = []
        
        unused = [h for h in retrieval.hits if not h.is_direct_hit and h.score >= 0.65]
        for nh in unused[:2]:
            title = page_meta.get(nh.page_id, {}).get("title", nh.page_id.split("/")[-1])
            suggestions.append(f"{title}具体是什么？")
        
        types_hit = {h.page_type for h in retrieval.hits}
        if "concept" in types_hit and "source-summary" not in types_hit:
            suggestions.append("这些结论的原始论文数据是什么？")
        
        if graph:
            for h in retrieval.hits[:3]:
                neighbors = graph.get_neighbors(h.page_id)
                for nb in list(neighbors)[:2]:
                    if nb not in {h.page_id for h in retrieval.hits}:
                        title = page_meta.get(nb, {}).get("title", nb.split("/")[-1])
                        if len(title) < 20:
                            suggestions.append(f"{title}和这个问题有什么关系？")
                        break
                if len(suggestions) >= 3:
                    break
        return list(dict.fromkeys(suggestions))[:3]

    def _extract_sources(self, retrieval: RetrievalResult) -> list[dict]:
        
        sources = []
        for i, h in enumerate(retrieval.hits):
            sources.append({
                "index": i + 1,
                "page_id": h.page_id,
                "page_type": h.page_type,
                "relevance": round(h.final_score, 3),
                "is_direct_hit": h.is_direct_hit,
                "hit_sections": h.hit_sections,
                "source_papers": h.source_papers[:5],
            })
        return sources
