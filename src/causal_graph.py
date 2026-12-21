# -*- coding: utf-8 -*-
"""Page-level causal adjacency graph for retrieval expansion."""
from __future__ import annotations

import glob
import io
import json
import os
import re

CAUSAL_PREDS = {"导致", "传导至", "影响", "抑制", "促进", "加剧"}
MIN_EDGE_COUNT = 100


SYN = {
    "泡粮(一)水温": "泡粮水温", "泡粮(二)水温": "泡粮水温", "泡粮(三)水温": "泡粮水温",
    "泡粮水温过高": "泡粮水温", "泡粮水温偏低": "泡粮水温",
    "粮食偏硬": "熟粮偏硬",
    "箱温偏高": "箱温异常", "箱温整体偏高": "箱温异常", "箱温略高": "箱温异常",
    "透心性稍差": "不透心", "分箱温差大": "温差过大",
    "跳闸": "跳停", "链条断裂": "故障",
}


def _canon(s: str) -> str:
    for v, c in SYN.items():
        s = s.replace(v, c)
    return s


class CausalGraph:
    

    def __init__(self, vault_path: str):
        self.adj: dict[str, list[tuple[str, str, float]]] = {}
        self._load_triples(vault_path)
        self._load_event_edges(vault_path)

    def neighbors(self, page_id: str) -> list[tuple[str, str, float]]:
        
        return self.adj.get(page_id, [])

    
    def _load_triples(self, vault_path: str) -> None:
        p = os.path.join(vault_path, "attachments", "triples.json")
        if not os.path.exists(p):
            return
        try:
            data = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            return
        for e in data:
            if e.get("p") not in CAUSAL_PREDS:
                continue
            if e.get("s_type") != "P" or e.get("o_type") != "P":
                continue
            s = self._page_id(e.get("s", ""))
            o = self._page_id(e.get("o", ""))
            if s and o:
                self._add(s, o, e["p"], 1.0)

    
    def _load_event_edges(self, vault_path: str) -> None:
        p = os.path.join(vault_path, "00.raw", "_derived", "causal_edges.json")
        diag_dir = os.path.join(vault_path, "10.wiki", "diagnostics")
        if not (os.path.exists(p) and os.path.isdir(diag_dir)):
            return
        graphs = {}
        for fp in sorted(glob.glob(os.path.join(diag_dir, "*.md"))):
            m = re.match(r".*[\\/](\d+)-", fp)
            if not m:
                continue
            gid = int(m.group(1))
            if gid == 0:
                continue
            t = io.open(fp, encoding="utf-8").read()
            fm = t.split("---", 2)[1] if t.startswith("---") else ""
            kwm = re.search(r"^symptom_keywords:\s*\[([^\]]*)\]", fm, re.M)
            kws = [k.strip().strip("\"'") for k in kwm.group(1).split(",")
                   if k.strip()] if kwm else []
            graphs[gid] = {"keywords": kws, "title": os.path.basename(fp)[:-3]}
        if not graphs:
            return
        try:
            data = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            return

        entity_page: dict[str, int] = {}

        def page_of(entity: str):
            e = _canon(entity.rstrip("*"))
            if e in entity_page:
                return entity_page[e]
            best, best_s = None, 0
            for gid, g in graphs.items():
                s = sum(1 for kw in g["keywords"]
                        if kw and len(kw) >= 2 and (kw in e or e in kw))
                if s > best_s:
                    best, best_s = gid, s
            entity_page[e] = best
            return best

        for e in data.get("edge_counts", []):
            if e.get("r") not in ("导致", "可能", "加剧"):
                continue
            count = e.get("count", 0)
            if count < MIN_EDGE_COUNT:
                continue
            sp = page_of(e["s"])
            op = page_of(e["o"])
            if sp and op and sp != op:
                self._add(f"diagnostics/{graphs[sp]['title']}",
                          f"diagnostics/{graphs[op]['title']}",
                          e["r"], min(count / 1000.0, 3.0))

    @staticmethod
    def _page_id(link: str):
        m = re.match(r"\[\[10\.wiki/([^\]]+)\]\]", link or "")
        return m.group(1) if m else None

    def _add(self, s: str, o: str, label: str, weight: float) -> None:
        self.adj.setdefault(s, []).append((o, label, weight))
