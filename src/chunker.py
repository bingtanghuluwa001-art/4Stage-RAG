"""Small-to-Large chunker."""

import re
from dataclasses import dataclass, field
from typing import Optional

from src.vault_parser import ParsedPage, Section


@dataclass
class ChunkPair:
    
    chunk_id: str                  
    index_text: str                
    metadata: dict                 # ChromaDB metadata
    page_id: str = ""
    section_index: int = 0


class VaultChunker:
    

    
    
    MIN_SECTION_CHARS = 50
    
    STRIP_SECTIONS = {"被引用", "来源"}
    
    MAX_RELATED_IN_PREFIX = 5

    def __init__(self, strip_sections: set = None, min_chars: int = None):
        if strip_sections is not None:
            self.STRIP_SECTIONS = strip_sections
        if min_chars is not None:
            self.MIN_SECTION_CHARS = min_chars

    def chunk(self, parsed: ParsedPage, page_meta: dict = None) -> list[ChunkPair]:
        
        page_type = parsed.frontmatter.get("type", "raw")
        tags = parsed.frontmatter.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",")]

        related = parsed.frontmatter.get("related", [])
        if isinstance(related, list):
            related_clean = []
            for r in related[:self.MAX_RELATED_IN_PREFIX]:
                if isinstance(r, str):
                    related_clean.append(r.strip("[]").replace("10.wiki/", "").replace(".md", ""))
            related = related_clean
        else:
            related = []

        
        clean = [s for s in parsed.sections
                 if s.title not in self.STRIP_SECTIONS]

        
        merged = self._merge_short_sections(clean)

        if not merged:
            return []

        
        extra_context = ""
        if page_type == "diagnostic":
            symptoms = parsed.frontmatter.get("symptom_keywords", [])
            anomaly = parsed.frontmatter.get("anomaly_criteria", "")
            if symptoms:
                extra_context = f"\n[异常关键词: {', '.join(symptoms[:10])}]"
            if anomaly:
                extra_context += f"\n[异常判定: {anomaly[:200]}]"

        meta_prefix = self._build_meta_prefix(parsed.page_id, page_type, tags, related) + extra_context

        
        pairs = []
        for i, sec in enumerate(merged):
            chunk_id = f"{parsed.page_id}__{i}"

            
            index_text = f"{meta_prefix}\n\n## {sec.title}\n{sec.content}"

            
            source_papers = []
            source_raw = parsed.frontmatter.get("source", "")
            if source_raw:
                source_papers.append(source_raw)

            pairs.append(ChunkPair(
                chunk_id=chunk_id,
                index_text=index_text,
                page_id=parsed.page_id,
                section_index=i,
                metadata={
                    "page_id": parsed.page_id,
                    "page_type": page_type,
                    "section_title": sec.title,
                    "section_index": i,
                    "total_sections": len(merged),
                    "tags": tags,
                    "has_table": sec.has_table,
                    "char_count": sec.char_count,
                    "source_papers": source_papers,
                }
            ))

        return pairs

    def _merge_short_sections(self, sections: list[Section]) -> list[Section]:
        
        if len(sections) <= 1:
            return sections

        merged = []
        buffer: Optional[Section] = None

        for sec in sections:
            if sec.char_count < self.MIN_SECTION_CHARS:
                if buffer is not None:
                    
                    buffer.content += f"\n\n## {sec.title}\n{sec.content}"
                    buffer.char_count += sec.char_count
                    buffer.has_table = buffer.has_table or sec.has_table
                else:
                    
                    buffer = Section(
                        title=sec.title, content=sec.content,
                        index=sec.index, char_count=sec.char_count,
                        has_table=sec.has_table
                    )
            else:
                if buffer is not None:
                    
                    sec.content = f"## {buffer.title}\n{buffer.content}\n\n## {sec.title}\n{sec.content}"
                    sec.char_count += buffer.char_count
                    sec.has_table = sec.has_table or buffer.has_table
                    buffer = None
                merged.append(sec)

        
        if buffer is not None and merged:
            last = merged[-1]
            last.content += f"\n\n## {buffer.title}\n{buffer.content}"
            last.char_count += buffer.char_count
            last.has_table = last.has_table or buffer.has_table
        elif buffer is not None:
            merged.append(buffer)

        return merged

    def _build_meta_prefix(self, page_id: str, page_type: str,
                           tags: list, related: list) -> str:
        
        parts = [
            f"[页面: {page_id}]",
            f"[类型: {page_type}]",
        ]
        if tags:
            parts.append(f"[标签: {', '.join(tags)}]")
        if related:
            parts.append(f"[关联: {', '.join(related)}]")
        return "\n".join(parts)
