"""Export the instance-layer data corpus for baselines."""

import csv
import hashlib
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

CONFIG_PATH = os.path.join(REPO, "config.yaml")
OUT_DIR = os.path.join(HERE, "_data")
OUT_JSONL = os.path.join(OUT_DIR, "data_v1.jsonl")
OUT_META = os.path.join(OUT_DIR, "data_v1.meta.json")


#









#


EXCLUDE = {
    "anomaly_detail": "原始台账（工序标签词汇与题库不一致）；保留 events（= data_module 的输入）",
    "anomaly_std": "标准化子集，不是 B 类 gold 的口径（gold 以事件表为准）",
    "kpi_timeseries": "与 monthly_kpi 同 schema 但多数列空；gold 取自 monthly_kpi",
}


def render_csv_row(headers: list[str], row: list[str]) -> str:
    parts = []
    for h, v in zip(headers, row):
        v = (v or "").strip()
        if v:
            parts.append(f"{h}={v}")
    return " | ".join(parts)


def read_csv_rows(path: str) -> tuple[list[str], list[list[str]]]:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with io.open(path, encoding=enc, newline="") as f:
                rd = list(csv.reader(f))
            if not rd:
                return [], []
            return rd[0], rd[1:]
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"编码识别失败: {path}")


def render_json_record(rec) -> str:
    if isinstance(rec, dict):
        return " | ".join(f"{k}={str(v).strip()}" for k, v in rec.items() if str(v).strip())
    return str(rec)


def main() -> int:
    t0 = time.time()
    cfg = yaml.safe_load(io.open(CONFIG_PATH, encoding="utf-8"))
    vault = cfg["vault"]["path"]
    sources = cfg["data_module"]["sources"]

    os.makedirs(OUT_DIR, exist_ok=True)
    docs, per_file, missing = [], {}, []

    for name, rel in sources.items():
        if name in EXCLUDE:
            print(f"[data] 跳过 {name:20s} —— {EXCLUDE[name]}")
            per_file[name] = {"skipped": EXCLUDE[name]}
            continue
        path = os.path.join(vault, rel)
        if not os.path.exists(path):
            missing.append((name, rel))
            print(f"[data] !! 缺失 {name}: {rel}")
            continue
        ext = os.path.splitext(path)[1].lower()
        stem = os.path.splitext(os.path.basename(path))[0]
        n0 = len(docs)

        if ext == ".csv":
            headers, rows = read_csv_rows(path)
            for i, row in enumerate(rows, 1):
                text = render_csv_row(headers, row)
                if text.strip():
                    docs.append({"doc_id": f"data/{stem}/{i}", "source": name,
                                 "kind": "csv_row", "text": text})
        elif ext == ".json":
            with io.open(path, encoding="utf-8") as f:
                obj = json.load(f)
            recs = obj if isinstance(obj, list) else obj.get("data") or obj.get("records") or [obj]
            for i, rec in enumerate(recs, 1):
                text = render_json_record(rec)
                if text.strip():
                    docs.append({"doc_id": f"data/{stem}/{i}", "source": name,
                                 "kind": "json_record", "text": text})
        else:
            print(f"[data]   跳过未知格式 {name}: {ext}")
            continue

        per_file[name] = {"file": rel, "rows": len(docs) - n0,
                          "size_kb": round(os.path.getsize(path) / 1024, 1)}
        print(f"[data] {name:20s} {per_file[name]['rows']:7d} 条  "
              f"{per_file[name]['size_kb']:9.1f} KB")

    h = hashlib.sha256()
    for d in docs:
        h.update(d["doc_id"].encode()); h.update(b"\x00")
        h.update(d["text"].encode()); h.update(b"\x00")
    content_hash = "sha256:" + h.hexdigest()

    total_chars = sum(len(d["text"]) for d in docs)
    meta = {
        "corpus_version": "v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "boundary": "config.yaml 的 data_module.sources 全部条目（实例层源文件的客观定义）",
        "n_docs": len(docs),
        "total_chars": total_chars,
        "content_hash": content_hash,
        "per_file": per_file,
        "missing": missing,
        "excluded": EXCLUDE,
        "note": "CSV 一行=一文档；JSON 一条记录=一文档；同一数据主题只给一种表示（见 excluded）",
    }
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with io.open(OUT_META, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[data] 合计 {len(docs)} 条 / {total_chars:,} 字符 "
          f"（{total_chars/1e6:.1f} M 字符）")
    print(f"[data] content_hash = {content_hash}")
    print(f"[data] 已写 {os.path.relpath(OUT_JSONL, REPO)}"
          f"（{os.path.getsize(OUT_JSONL)/1e6:.1f} MB）、{os.path.relpath(OUT_META, REPO)}")
    print(f"[data] 耗时 {time.time()-t0:.1f}s")
    print(f"[data] ⚠️ embedding 成本粗估：≈{total_chars/1.4/1e6:.1f} M tokens"
          f"（中文 1.4 字符/token）—— 三档共建时共用缓存，实际只嵌一次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
