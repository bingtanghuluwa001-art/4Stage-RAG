"""Obsidian vault parser."""

import os
import re
import yaml
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class Section:
    
    title: str           
    content: str         
    index: int           
    char_count: int      
    has_table: bool      


@dataclass
class ParsedPage:
    
    path: str                      
    page_id: str                   
    frontmatter: dict = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)
    out_links: list[str] = field(default_factory=list)
    raw_body: str = ""


class VaultParser:
    

    
    H2_PATTERN = re.compile(r'^## (.+)$', re.MULTILINE)

    def __init__(self, vault_path: str):
        self.vault_path = Path(vault_path)
        if not self.vault_path.exists():
            raise FileNotFoundError(f"Vault 路径不存在: {vault_path}")

    def parse_all(self) -> list[ParsedPage]:
        
        pages = []
        wiki_dir = self.vault_path / "10.wiki"

        if not wiki_dir.exists():
            return pages

        for root, dirs, files in os.walk(wiki_dir):
            
            dirs[:] = [d for d in dirs if d != "QA系统"]

            for fname in files:
                if fname.endswith(".md") and fname != "README.md":
                    fpath = os.path.join(root, fname)
                    try:
                        page = self.parse(fpath)
                        pages.append(page)
                    except Exception as e:
                        print(f"[Parser] 警告: 解析失败 {fpath}: {e}")

        return pages

    def parse(self, file_path: str) -> ParsedPage:
        
        with open(file_path, "r", encoding="utf-8") as f:
            raw = f.read()

        
        
        
        
        frontmatter = {}
        body = raw
        if re.match(r"^---\s*$", raw, re.MULTILINE):
            parts = re.split(r"^---\s*$", raw, maxsplit=2, flags=re.MULTILINE)
            if len(parts) >= 3:
                fm_block, body = parts[1], parts[2]
            else:
                heading = re.search(r"^#+ .+$", raw, re.MULTILINE)
                if heading:
                    fm_block = raw[raw.find("\n") + 1:heading.start()]
                    body = raw[heading.start():]
                else:
                    fm_block = ""
            try:
                fm = yaml.safe_load(fm_block)
                if isinstance(fm, dict):
                    frontmatter = fm
            except yaml.YAMLError:
                pass

        
        page_id = self._compute_page_id(file_path)

        
        out_links = self._extract_wikilinks(body)

        
        sections = self._split_sections(body)

        return ParsedPage(
            path=file_path,
            page_id=page_id,
            frontmatter=frontmatter,
            sections=sections,
            out_links=out_links,
            raw_body=body,
        )

    def _compute_page_id(self, file_path: str) -> str:
        
        
        path = file_path.replace("\\", "/")

        
        parts = path.split("/")
        for i, p in enumerate(parts):
            if p in ("10.wiki", "00.raw"):
                
                sub_path = "/".join(parts[i + 1:])
                return re.sub(r'\.md$', '', sub_path)

        
        fname = parts[-1]
        return re.sub(r'\.md$', '', fname)

    def _extract_wikilinks(self, text: str) -> list[str]:
        
        links = re.findall(r'\[\[([^\]]+)\]\]', text)
        normalized = []
        for link in links:
            norm = self._normalize_link(link)
            if norm:
                normalized.append(norm)
        return normalized

    def _normalize_link(self, link: str) -> str:
        
        
        link = link.strip("[]")

        
        if "|" in link:
            link = link.split("|")[0]

        
        link = re.sub(r'\.md$', '', link)

        
        link = re.sub(r'^(10\.wiki|00\.raw)/', '', link)

        return link.strip()

    def _split_sections(self, body: str) -> list[Section]:
        
        body = body.strip()
        
        body = re.sub(r'^#\s+.+\n', '', body)

        sections = []
        index = 0

        
        first_h2 = re.search(r'^## ', body, re.MULTILINE)
        if first_h2 and body[:first_h2.start()].strip():
            intro = body[:first_h2.start()].strip()
            sections.append(Section(
                title="引言",
                content=intro,
                index=index,
                char_count=len(intro),
                has_table=("|" in intro and "---" in intro),
            ))
            index += 1
            body = body[first_h2.start():]

        
        parts = re.split(r'(?=^## )', body.strip(), flags=re.MULTILINE)

        for part in parts:
            part = part.strip()
            if not part:
                continue

            lines = part.split("\n", 1)
            title = lines[0].strip("# ").strip()
            content = lines[1].strip() if len(lines) > 1 else ""

            
            has_table = "|" in content and "---" in content

            sections.append(Section(
                title=title,
                content=content,
                index=index,
                char_count=len(content),
                has_table=has_table,
            ))
            index += 1

        return sections

    def build_page_meta(self, pages: list[ParsedPage]) -> dict:
        
        page_meta = {}
        for page in pages:
            ptype = page.frontmatter.get("type", "raw")
            tags = page.frontmatter.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]

            related = page.frontmatter.get("related", [])
            if isinstance(related, list):
                related_ids = []
                for r in related:
                    if isinstance(r, str):
                        rid = self._normalize_link(r.strip("[]"))
                        related_ids.append(rid)
            else:
                related_ids = []

            
            source_papers = []
            source_raw = page.frontmatter.get("source", "")
            if source_raw:
                source_papers.append(source_raw)

            
            sections_info = []
            clean_sections = []
            for sec in page.sections:
                if sec.title in ("被引用", "来源"):
                    continue
                sections_info.append({
                    "title": sec.title,
                    "content": sec.content,
                    "char_count": sec.char_count,
                    "has_table": sec.has_table,
                    "index": sec.index,
                })
                clean_sections.append(f"## {sec.title}\n{sec.content}")

            full_text = "\n\n".join(clean_sections)

            
            diagnostic_tree = page.frontmatter.get("diagnostic_tree", [])
            cooccurrence = self._extract_cooccurrence(full_text) if diagnostic_tree else []

            page_meta[page.page_id] = {
                "type": ptype,
                "tags": tags,
                "diagnostic_tree": diagnostic_tree,
                "cooccurrence": cooccurrence,
                "updated": str(page.frontmatter.get("updated", "")),
                "related_ids": related_ids,
                "sections": sections_info,
                "full_text": full_text,
                "source_papers": source_papers,
                "out_links": page.out_links,
                "char_count": len(full_text),
                "title": self._extract_title(page.raw_body),
                
                "anomaly_criteria": str(page.frontmatter.get("anomaly_criteria", "")),
                "symptom_keywords": page.frontmatter.get("symptom_keywords", []),
                "process": str(page.frontmatter.get("process", "")),
                "severity": str(page.frontmatter.get("severity", "")),
            }

        return page_meta

    def _extract_title(self, raw_body: str) -> str:
        
        m = re.search(r'^# (.+)$', raw_body, re.MULTILINE)
        if m:
            return m.group(1).strip()
        return ""

    def _extract_cooccurrence(self, full_text: str) -> list[dict]:
        
        rows = []
        
        for m in re.finditer(r'\|\s*(.+?)\s*\|\s*\*{0,2}(\d+%)\*{0,2}\s*\|', full_text):
            node_desc = m.group(1).strip()
            rate = m.group(2)
            
            proc_match = re.match(r'(\S+)[.·\s]', node_desc)
            source_proc = ""
            if proc_match:
                raw_proc = proc_match.group(1)
                for p in ["泡粮", "蒸粮", "糖化", "发酵", "吊酒", "入槽车", "馏酒"]:
                    if p in raw_proc:
                        source_proc = "发酵" if p == "入槽车" else ("吊酒" if p == "馏酒" else p)
                        break
            rows.append({
                "node": node_desc[:50],
                "rate": rate,
                "process": source_proc,
            })
        return rows
