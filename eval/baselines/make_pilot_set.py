"""Generate the pilot40 smoke-test question set."""

import io
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

EVAL_SET = os.path.join(REPO, "eval", "question_bank", "paper_eval_set.yaml")
OUT = os.path.join(REPO, "eval", "question_bank", "pilot40.yaml")
SEED = 20260914
EXCLUDE = {"C-114", "C-116", "C-133"}      

QUOTA = {
    "A": {"param": 5, "definition": 3, "principle": 2},
    "B": {"kpi": 4, "anomaly": 3, "quality": 3},
    "C": {"graph": 5, "log": 5},
    "D": {"d1": 4, "d2": 3, "d3": 3},
}


def main() -> int:
    items = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8"))["items"]
    by_key = {}
    for it in items:
        if it["id"] in EXCLUDE:
            continue
        by_key.setdefault((it.get("class"), it.get("subtype")), []).append(it)

    rng = random.Random(SEED)
    picked, cover = [], []
    for cls, subs in QUOTA.items():
        for sub, n in subs.items():
            pool = by_key.get((cls, sub), [])
            if len(pool) < n:
                print(f"[pilot] !! {cls}/{sub} 只有 {len(pool)} 题，配额 {n}")
                n = len(pool)
            sel = rng.sample(pool, n)
            picked.extend(sel)
            cover.append({"class": cls, "subtype": sub, "n": len(sel), "pool": len(pool)})

    picked.sort(key=lambda x: x["id"])
    meta = {
        "name": "pilot40",
        "purpose": "冒烟测试：4 档基线 × 40 题 → 判分（主表开跑前打穿链路）",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "source": os.path.relpath(EVAL_SET, REPO).replace("\\", "/"),
        "n": len(picked),
        "quota": QUOTA,
        "excluded_boundary_cases": sorted(EXCLUDE),
        "coverage": cover,
        "note": "同一批题跑所有档；固定种子可复现；本文件冻结后不得改（改则四档不可比）",
    }
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump({"meta": meta, "items": picked}, f, allow_unicode=True, sort_keys=False)

    print(f"[pilot] 已写 {os.path.relpath(OUT, REPO)}：{len(picked)} 题")
    for c in cover:
        print(f"    {c['class']}/{c['subtype']:12s} {c['n']}（池 {c['pool']}）")
    print("[pilot] 题号：", ", ".join(x["id"] for x in picked))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
