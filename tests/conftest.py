"""Pytest fixtures: build a synthetic mini vault for tests."""

import os
import tempfile
import pytest
from pathlib import Path


@pytest.fixture
def mini_vault_dir():
    
    with tempfile.TemporaryDirectory() as tmpdir:
        vault = Path(tmpdir) / "白酒"
        wiki = vault / "10.wiki"
        concepts = wiki / "concepts"
        sources = wiki / "sources"
        entities = wiki / "entities"

        for d in [concepts, sources, entities]:
            d.mkdir(parents=True)

        
        (concepts / "高级醇.md").write_text("""---
type: concept
tags: [风味, 品质控制]
updated: 2026-06-01
related:
  - "[[10.wiki/concepts/乙乳比]]"
  - "[[10.wiki/concepts/发酵温度与酒质]]"
  - "[[10.wiki/sources/发酵温度与酒质等级_示例2023]]"
---

# 高级醇

## 定义
高级醇（Higher Alcohols），也称杂醇油，是指碳原子数大于 2 的醇类物质。主要包括正丙醇、异丁醇、异戊醇等成分，是白酒中重要的风味物质。

## 来源途径
高级醇主要通过 Ehrlich 途径由氨基酸代谢产生，同时糖代谢也会产生少量高级醇。参见 [[concepts/乙乳比]] 了解相关机理。

## 调控手段
| 手段 | 效果 | 机制 |
|------|------|------|
| 控温发酵 | 高级醇下降 | 降低酵母代谢速率 |
| 根霉适量 | 异戊醇下降 | 碳流转向酯类合成 |

## 目标值
示例研究通过优化发酵工艺参数，将高级醇总量降至合理范围。

## 被引用
- [[concepts/降杂提质]]
""", encoding="utf-8")

        
        (concepts / "发酵温度与酒质.md").write_text("""---
type: concept
tags: [发酵, 品质控制]
updated: 2026-06-01
related:
  - "[[10.wiki/concepts/高级醇]]"
  - "[[10.wiki/concepts/控温发酵]]"
  - "[[10.wiki/sources/发酵温度与酒质等级_示例2023]]"
---

# 发酵温度与酒质

## 定义
发酵温度是影响白酒品质的关键参数，直接决定微生物代谢速率和风味代谢产物的比例。

## 关键数据
示例作者 (2023) 实验表明，入温 17~21℃ 时优级酒占比最高，达到约 60% 的优级率。

## 来源
- [[sources/发酵温度与酒质等级_示例2023]]
""", encoding="utf-8")

        
        (sources / "发酵温度与酒质等级_示例2023.md").write_text("""---
type: source-summary
source: 00.raw/articles/发酵温度与酒质等级_示例2023.pdf
tags: [发酵, 温度]
confidence: verified
updated: 2026-06-01
related:
  - "[[concepts/发酵温度与酒质]]"
---

# 发酵温度与酒质等级

## 元信息
| 字段 | 值 |
|------|-----|
| 作者 | 示例作者 |
| 机构 | 某清香型白酒企业 |
| 期刊 | 示例期刊，2023 |

## 研究目的
探究不同发酵温度对小曲清香型白酒酒质等级的影响规律，为实际生产提供最优温度参数。

## 方法
设置 16℃、18℃、20℃、22℃、24℃ 五个温度梯度进行单因素实验，每个梯度设置三个平行组。

## 关键数据
实验结果表明入温 17~21℃ 时优级酒占比最高，达到约 60%，高于其他温度梯度组。

## 结论
17~21℃ 是示例产区小曲清香白酒的适宜入温范围，可供类似工艺参考。

## 来源
- [[00.raw/articles/发酵温度与酒质等级_示例2023.pdf]]
""", encoding="utf-8")

        
        (entities / "示例酒企.md").write_text("""---
type: entity
tags: [企业, 品牌]
updated: 2026-06-01
related:
  - "[[concepts/清香型白酒]]"
  - "[[concepts/发酵温度与酒质]]"
---

# 示例酒企

## 基本信息
某清香型白酒企业，是清香型白酒的典型代表企业。

## 工艺特点
以高粱为原料，大曲为糖化发酵剂，采用清蒸清烧工艺酿造而成。

## 历史传承
示例酒企拥有四千余年的酿造历史，是中国白酒产业的活化石之一。
""", encoding="utf-8")

        
        diagnostics = wiki / "diagnostics"
        diagnostics.mkdir(parents=True)
        (diagnostics / "02-蒸粮-泡粮水分异常根因图谱.md").write_text("""---
type: diagnostic
process: 泡粮
severity: high
anomaly_criteria: "泡粮后粮食吸水不足，水分偏低。感官标准：轻掐不开，内有大量白芯。"
symptom_keywords: [泡粮水分, 吸水不足, 白芯, 泡粮时间不足, 泡粮水温低]
diagnostic_tree:
  - cause: 泡粮水温偏低——低于工艺下限
    probability: 0.45
    evidence_count: 120
    process: 泡粮
    check:
      - "查泡粮水温记录，是否低于工艺下限"
      - "查泡粮桶上下层水温差是否符合要求"
    fix:
      - "当前批次蒸粮补偿：按工艺要求调整焖粮水温"
      - "当前批次糖化补偿：按工艺要求调整入箱温度"
      - "下个批次：严格按泡粮质量标准执行"
    references:
      - site/01-泡粮工序
  - cause: 泡粮时间不足——未达到工艺时长
    probability: 0.35
    evidence_count: 120
    process: 泡粮
    check:
      - "查泡粮开始时间和放粮时间，计算实际浸泡时长"
    fix:
      - "浸泡不足时：按工艺要求延长泡粮时间"
    references:
      - site/01-泡粮工序
  - cause: 泡粮桶漏水或底阀未关严
    probability: 0.12
    evidence_count: 80
    process: 泡粮
    check:
      - "查泡粮桶底阀是否关闭"
    fix:
      - "发现漏水及时补泡粮水——检查阀门是否关严"
    references:
      - site/01-泡粮工序
tags: [泡粮, 水分, 吸水不足, 异常诊断]
updated: 2026-06-13
related:
  - "[[10.wiki/diagnostics/01-蒸粮-泡粮粮食泡糊异常根因图谱]]"
  - "[[10.wiki/concepts/蒸煮参数优化]]"
---
# 泡粮水分异常根因图谱

## 问题描述
泡粮吸水不足意味着蒸粮的起点就已经落后。

## 共现分析
| 下游节点 | 共现率 | 含义 |
|---------|:---:|------|
| 蒸粮.熟粮偏硬 | **82%** | 泡粮不足→蒸粮偏硬 |
| 入槽车.入槽车温度偏低 | 80% | 偏硬粮食控温需要更多降温 |
""", encoding="utf-8")

        yield str(vault)
