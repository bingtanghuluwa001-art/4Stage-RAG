"""Export a normalized baseline corpus from vault pages."""

import argparse
import hashlib
import io
import json
import os
import pickle
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

from src.utils import Config
from src.vault_parser import VaultParser

PAGE_META = os.path.join(REPO, "data", "page_meta.pkl")
OUT_DIR = os.path.join(HERE, "_corpus")
OUT_JSONL = os.path.join(OUT_DIR, "corpus_v1.jsonl")
OUT_META = os.path.join(OUT_DIR, "corpus_v1.meta.json")

CONFIG_PATH = os.path.join(REPO, "config.yaml")
H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def collect_pages() -> tuple[list[dict], dict]:
    
    config = Config.from_yaml(CONFIG_PATH)
    skip_types = set(config.index.skip_types)
    skip_dirs = set(config.index.skip_dirs)

    parser = VaultParser(config.vault.path)
    pages = parser.parse_all()
    print(f"[corpus] vault 解析: {len(pages)} 页（已排除 README.md / QA系统 目录）")

    rows, skipped = [], []
    for p in pages:
        ptype = p.frontmatter.get("type", "raw")
        if ptype in skip_types:
            skipped.append((p.page_id, f"skip_types={ptype}"))
            continue
        if any(d in p.page_id for d in skip_dirs):
            skipped.append((p.page_id, "skip_dirs"))
            continue
        text = p.raw_body or ""
        if not text.strip():
            skipped.append((p.page_id, "空正文"))
            continue
        m = H1_RE.search(text)
        rows.append({
            "page_id": p.page_id,
            "page_type": ptype,
            "title": m.group(1).strip() if m else "",
            "text": text,
        })

    print(f"[corpus] 过滤后: {len(rows)} 页；跳过 {len(skipped)} 页")
    for pid, why in skipped:
        print(f"[corpus]   跳过 {pid}（{why}）")
    return rows, {"vault_path": config.vault.path,
                  "skip_types": sorted(skip_types), "skip_dirs": sorted(skip_dirs)}


def content_hash(rows: list[dict]) -> str:
    
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["page_id"]):
        h.update(r["page_id"].encode("utf-8")); h.update(b"\x00")
        h.update(r["text"].encode("utf-8")); h.update(b"\x00")
    return "sha256:" + h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验，不写文件")
    args = ap.parse_args()

    t0 = time.time()
    rows, cfg_info = collect_pages()

    n_chars = sum(len(r["text"]) for r in rows)
    n_h1 = sum(1 for r in rows if r["title"])
    print(f"[corpus] 总字符: {n_chars}")
    print(f"[corpus] 含 H1 标题的页: {n_h1}/{len(rows)}")

    
    with open(PAGE_META, "rb") as f:
        meta = pickle.load(f)
    only_here = sorted({r["page_id"] for r in rows} - set(meta))
    only_meta = sorted(set(meta) - {r["page_id"] for r in rows})
    page_set_ok = not only_here and not only_meta
    print(f"[corpus] 校验 vs page_meta: 页集合{'一致' if page_set_ok else '不一致'} "
          f"（本脚本多 {len(only_here)}，page_meta 多 {len(only_meta)}）")
    if not page_set_ok:
        print(f"[corpus]   !! 仅本脚本有: {only_here[:5]}")
        print(f"[corpus]   !! 仅 page_meta 有: {only_meta[:5]}")
        print("[corpus]   !! 校验未通过 —— 停止导出，请人工裁决")
        return 2

    
    char_delta = n_chars - sum(len(m.get("full_text", "")) for m in meta.values())

    out_meta = {
        "corpus_version": "v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "text_source": "ParsedPage.raw_body（去 YAML frontmatter、保留 H1 与全部正文节）",
        "source_files": "./vault/10.wiki（去 README/_triples 等非知识页）",
        "filter": cfg_info,
        "n_pages": len(rows),
        "total_chars": n_chars,
        "n_pages_with_h1": n_h1,
        "content_hash": content_hash(rows),
        "includes_frontmatter": False,
        "includes_page_title": True,
        "chars_delta_vs_full_text": char_delta,
        "history": [
            "v1 初版（2026-09-13 早）：取 page_meta.full_text；同日改用 raw_body（原口径退化为"
            "我们解析器的产物，且不带标题），旧版未被子系统消费，已覆盖"
        ],
        "elapsed_sec": round(time.time() - t0, 3),
    }

    if args.check:
        print(f"[corpus] --check：未写文件。content_hash = {out_meta['content_hash']}")
        return 0

    os.makedirs(OUT_DIR, exist_ok=True)
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with io.open(OUT_META, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out_meta, f, ensure_ascii=False, indent=2)

    print(f"[corpus] 已写: {os.path.relpath(OUT_JSONL, REPO)}")
    print(f"[corpus] 已写: {os.path.relpath(OUT_META, REPO)}")
    print(f"[corpus] content_hash = {out_meta['content_hash']}")
    print(f"[corpus] 相对旧口径字符差 = {char_delta:+d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
