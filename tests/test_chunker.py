"""Tests for VaultChunker."""

import pytest
from src.vault_parser import VaultParser
from src.chunker import VaultChunker


class TestVaultChunker:
    @pytest.fixture
    def chunker(self):
        return VaultChunker()

    def test_light_page_index_chunks(self, mini_vault_dir, chunker):
        
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        gaofeng = next(p for p in pages if p.page_id == "concepts/高级醇")
        pairs = chunker.chunk(gaofeng)

        
        assert len(pairs) >= 3

        
        for p in pairs:
            assert p.page_id == "concepts/高级醇"
            assert p.metadata["page_type"] == "concept"
        assert any("Ehrlich 途径" in p.index_text for p in pairs)

    def test_heavy_page_returns_neighbors(self, mini_vault_dir, chunker):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        source = next(p for p in pages if p.page_id.startswith("sources/"))
        pairs = chunker.chunk(source)

        
        assert len(pairs) >= 1

        
        for p in pairs:
            assert p.metadata["page_type"] == "source-summary"
            assert p.metadata["page_id"] == source.page_id
            assert "section_title" in p.metadata
            assert "section_index" in p.metadata

    def test_meta_prefix_injection(self, mini_vault_dir, chunker):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        gaofeng = next(p for p in pages if p.page_id == "concepts/高级醇")
        pairs = chunker.chunk(gaofeng)

        assert len(pairs) > 0
        first = pairs[0]
        assert "[页面: concepts/高级醇]" in first.index_text
        assert "[类型: concept]" in first.index_text
        assert "[标签:" in first.index_text

    def test_noise_stripping(self, mini_vault_dir, chunker):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        gaofeng = next(p for p in pages if p.page_id == "concepts/高级醇")
        pairs = chunker.chunk(gaofeng)

        
        for p in pairs:
            assert "## 被引用" not in p.index_text, \
                "索引文本应剥离噪声节"

    def test_chunk_metadata(self, mini_vault_dir, chunker):
        parser = VaultParser(mini_vault_dir)
        pages = parser.parse_all()

        gaofeng = next(p for p in pages if p.page_id == "concepts/高级醇")
        pairs = chunker.chunk(gaofeng)

        for p in pairs:
            assert p.metadata["page_id"] == "concepts/高级醇"
            assert p.metadata["page_type"] == "concept"
            assert "section_title" in p.metadata
            assert "section_index" in p.metadata
