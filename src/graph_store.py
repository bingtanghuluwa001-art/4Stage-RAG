"""Wiki-link knowledge graph manager."""

import os
import re
import networkx as nx
from collections import defaultdict

from src.vault_parser import ParsedPage


class GraphStore:
    

    def __init__(self):
        self.G = nx.DiGraph()
        self._pagerank: dict[str, float] = {}

    def build_from_pages(self, pages: list[ParsedPage], page_meta: dict = None):
        
        
        known_ids = {p.page_id for p in pages}

        
        if page_meta:
            known_ids.update(page_meta.keys())

        
        for page in pages:
            ptype = page.frontmatter.get("type", "raw")
            tags = page.frontmatter.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]

            self.G.add_node(
                page.page_id,
                type=ptype,
                tags=tags,
                title=self._extract_title(page.raw_body),
            )

        
        for page in pages:
            for link in page.out_links:
                target = self._resolve_link(link, known_ids)
                if target and target in known_ids and target != page.page_id:
                    self.G.add_edge(
                        page.page_id, target,
                        weight=3, source="wikilink"
                    )

        
        for page in pages:
            related = page.frontmatter.get("related", [])
            if isinstance(related, list):
                for r in related:
                    if isinstance(r, str):
                        rid = self._normalize_related(r)
                        target = self._resolve_link(rid, known_ids)
                        if target and target in known_ids and target != page.page_id:
                            self.G.add_edge(
                                page.page_id, target,
                                weight=5, source="related"
                            )

        
        self.compute_pagerank()

    def get_neighbors(self, page_id: str) -> set[str]:
        
        if page_id not in self.G:
            return set()
        return set(self.G.successors(page_id))

    def get_in_neighbors(self, page_id: str) -> set[str]:
        
        if page_id not in self.G:
            return set()
        return set(self.G.predecessors(page_id))

    def pagerank(self) -> dict[str, float]:
        
        if self.G.number_of_nodes() == 0:
            return {}
        return nx.pagerank(self.G)

    def compute_pagerank(self) -> dict[str, float]:
        
        if self.G.number_of_nodes() == 0:
            self._pagerank = {}
            return {}
        raw = nx.pagerank(self.G)
        max_val = max(raw.values()) if raw else 1.0
        if max_val > 0:
            self._pagerank = {k: v / max_val for k, v in raw.items()}
        else:
            self._pagerank = {}
        return self._pagerank

    def get_pagerank(self, page_id: str) -> float:
        
        return self._pagerank.get(page_id, 0.0)

    def get_isolated_nodes(self) -> list[str]:
        
        return [n for n in self.G.nodes()
                if self.G.in_degree(n) == 0 and self.G.out_degree(n) == 0]

    def save(self, path: str):
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        nx.write_gml(self.G, path)

    @classmethod
    def load(cls, path: str) -> "GraphStore":
        
        gs = cls()
        if os.path.exists(path):
            gs.G = nx.read_gml(path)
            gs.compute_pagerank()
        return gs

    @property
    def node_count(self) -> int:
        return self.G.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.G.number_of_edges()

    @property
    def avg_degree(self) -> float:
        n = self.G.number_of_nodes()
        if n == 0:
            return 0.0
        return self.G.number_of_edges() / n

    def stats(self) -> dict:
        
        return {
            "nodes": self.node_count,
            "edges": self.edge_count,
            "avg_degree": round(self.avg_degree, 1),
            "isolated_nodes": len(self.get_isolated_nodes()),
        }

    

    def _resolve_link(self, link: str, known_ids: set[str]) -> str | None:
        
        if link in known_ids:
            return link

        
        matches = [n for n in known_ids if n.endswith(f"/{link}") or n == link]
        if len(matches) == 1:
            return matches[0]
        elif len(matches) > 1:
            return sorted(matches, key=lambda x: (len(x), x))[0]

        return None

    def _normalize_related(self, related_str: str) -> str:
        
        s = related_str.strip("[]")
        s = re.sub(r'^10\.wiki/', '', s)
        s = re.sub(r'\.md$', '', s)
        return s

    def _extract_title(self, raw_body: str) -> str:
        m = re.search(r'^# (.+)$', raw_body, re.MULTILINE)
        return m.group(1).strip() if m else ""
