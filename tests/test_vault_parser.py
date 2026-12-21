"""Tests for VaultParser."""

import pytest
from src.vault_parser import VaultParser


class TestVaultParser:
    def test_parse_concept_page(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        
        gaofeng = next(
            (p for p in pages if "高级醇" in p.page_id and "发酵温度" not in p.page_id),
            None
        )
        assert gaofeng is not None, "应找到高级醇页面"

        assert gaofeng.page_id == "concepts/高级醇"
        assert gaofeng.frontmatter["type"] == "concept"
        assert "风味" in gaofeng.frontmatter["tags"]
        assert len(gaofeng.sections) >= 4

        
        titles = {s.title for s in gaofeng.sections}
        assert "定义" in titles
        assert "调控手段" in titles

        
        assert len(gaofeng.out_links) > 0
        assert any("乙乳比" in l for l in gaofeng.out_links) or \
               any("降杂提质" in l for l in gaofeng.out_links)

    def test_parse_source_page(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        source = next(
            (p for p in pages if p.page_id.startswith("sources/")),
            None
        )
        assert source is not None, "应找到 source 页面"

        assert source.frontmatter["type"] == "source-summary"
        assert "confidence" in source.frontmatter
        assert source.frontmatter["confidence"] == "verified"

        
        titles = {s.title for s in source.sections}
        assert "关键数据" in titles
        assert "元信息" in titles

    def test_wikilink_normalization(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)

        
        assert parser._normalize_link("[[10.wiki/concepts/高级醇.md]]") == "concepts/高级醇"
        assert parser._normalize_link("[[10.wiki/concepts/高级醇]]") == "concepts/高级醇"
        assert parser._normalize_link("[[10.wiki/concepts/高级醇|显示文本]]") == "concepts/高级醇"
        
        assert parser._normalize_link("[[00.raw/papers/test.pdf]]") == "papers/test.pdf"
        assert parser._normalize_link("[[高级醇]]") == "高级醇"

    def test_page_id_computation(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)

        path = mini_vault_dir.replace("\\", "/") + "/10.wiki/concepts/高级醇.md"
        page_id = parser._compute_page_id(path)
        assert page_id == "concepts/高级醇"

        path2 = mini_vault_dir.replace("\\", "/") + "/10.wiki/sources/test_paper.md"
        page_id2 = parser._compute_page_id(path2)
        assert page_id2 == "sources/test_paper"

    def test_section_has_table_detection(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        gaofeng = next(p for p in pages if p.page_id == "concepts/高级醇")
        table_sections = [s for s in gaofeng.sections if s.has_table]
        assert len(table_sections) >= 1, "调控手段节应检测到表格"

    def test_build_page_meta(self, mini_vault_dir):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()
        meta = parser.build_page_meta(pages)

        assert len(meta) == len(pages)
        assert "concepts/高级醇" in meta
        assert meta["concepts/高级醇"]["type"] == "concept"
        assert len(meta["concepts/高级醇"]["full_text"]) > 100

    def test_diagnostic_page_meta_fields(self, mini_vault_dir):
        
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()
        meta = parser.build_page_meta(pages)

        diag_key = "diagnostics/02-蒸粮-泡粮水分异常根因图谱"
        assert diag_key in meta, f"应找到诊断页 {diag_key}"

        diag = meta[diag_key]
        assert diag["type"] == "diagnostic"
        
        assert "anomaly_criteria" in diag
        assert "泡粮后粮食吸水不足" in diag["anomaly_criteria"]
        assert "symptom_keywords" in diag
        assert "泡粮水分" in diag["symptom_keywords"]
        assert diag["process"] == "泡粮"
        assert diag["severity"] == "high"
        
        assert len(diag["diagnostic_tree"]) == 3
        assert diag["diagnostic_tree"][0]["probability"] == 0.45
        assert len(diag["cooccurrence"]) >= 1
        assert diag["cooccurrence"][0]["rate"] == "82%"

    def test_frontmatter_without_closing_delimiter(self, tmp_path):
        
        wiki = tmp_path / "白酒" / "10.wiki" / "concepts"
        wiki.mkdir(parents=True)
        (wiki / "测试页.md").write_text("""---
type: concept
tags: [测试]
related:
  - "[[10.wiki/concepts/其他]]"
# 测试页

## 数据表
| 字段 | 值 |
|------|-----|
| A | 1 |
""", encoding="utf-8")

        parser = VaultParser(str(tmp_path / "白酒"))
        pages = parser.parse_all()
        assert len(pages) == 1
        p = pages[0]

        
        assert p.frontmatter["type"] == "concept"
        assert p.frontmatter["tags"] == ["测试"]

        
        assert p.sections[0].title == "数据表"
        assert "| A | 1 |" in p.sections[0].content
        assert all(not s.title.startswith("---") for s in p.sections)

    def test_intro_paragraph_becomes_section(self, tmp_path):
        
        wiki = tmp_path / "白酒" / "10.wiki" / "concepts"
        wiki.mkdir(parents=True)
        (wiki / "测试页.md").write_text("""---
type: concept
tags: [测试]
---
# 测试页

这是定义性引言段落，应进入索引并可被检索。

## 第一节
正文内容一。

## 第二节
正文内容二。
""", encoding="utf-8")

        parser = VaultParser(str(tmp_path / "白酒"))
        p = parser.parse_all()[0]

        assert p.sections[0].title == "引言"
        assert "定义性引言段落" in p.sections[0].content
        assert [s.title for s in p.sections] == ["引言", "第一节", "第二节"]

        
        meta = parser.build_page_meta([p])
        assert "定义性引言段落" in meta[p.page_id]["full_text"]
