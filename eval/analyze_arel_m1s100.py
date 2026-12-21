"""Analyze A-rel cross-judge results on the 100-item M1 subset."""
import io
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

MODELS = ["deepseek", "qwen", "glm"]
JUDGES = ["deepseek", "qwen", "glm"]
DS_SCORE = "eval/results/score_rel_m1s100_{}.json"
CROSS = "eval/results/m1s100_arel_cross_{}.json"
OUT_JSON = "eval/results/m1s100_arel_analysis.json"
OUT_MD = "eval/results/m1s100_arel_report.md"


def load(p):
    return json.load(io.open(p, encoding="utf-8"))


def pearson(a, b):
    n = len(a)
    if n < 2:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = ((sum((x - ma) ** 2 for x in a) *
            sum((y - mb) ** 2 for y in b)) ** 0.5)
    return num / den if den else None


def rank(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def main():
    judge_maps = {}
    for m in MODELS:
        p = DS_SCORE.format(m)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = load(p)
        judge_maps.setdefault("deepseek", {})[m] = {
            x["id"]: x["avg"] for x in d["items"] if x.get("avg") is not None
        }
    for j in ("qwen", "glm"):
        p = CROSS.format(j)
        if not os.path.exists(p):
            continue
        d = load(p)
        for x in d["items"]:
            if x.get("avg") is not None:
                judge_maps.setdefault(j, {}).setdefault(x["model"], {})[x["id"]] = x["avg"]

    judges = [j for j in JUDGES if j in judge_maps]
    matrix = {}
    for j in judges:
        matrix[j] = {}
        for m in MODELS:
            vals = list(judge_maps[j].get(m, {}).values())
            matrix[j][m] = {
                "n": len(vals),
                "mean": round(statistics.mean(vals), 3) if vals else None,
                "std": round(statistics.pstdev(vals), 3) if vals else None,
            }

    pairwise = {}
    for i, j1 in enumerate(judges):
        for j2 in judges[i + 1:]:
            a, b = [], []
            for m in MODELS:
                x = judge_maps[j1].get(m, {})
                y = judge_maps[j2].get(m, {})
                for k in sorted(set(x) & set(y)):
                    a.append(x[k])
                    b.append(y[k])
            diffs = [abs(x - y) for x, y in zip(a, b)]
            pairwise[f"{j1}_vs_{j2}"] = {
                "n": len(a),
                "pearson": round(pearson(a, b), 3) if pearson(a, b) is not None else None,
                "spearman": round(pearson(rank(a), rank(b)), 3)
                if len(a) >= 2 else None,
                "mean_abs_diff": round(statistics.mean(diffs), 3) if diffs else None,
                "exact": sum(1 for x, y in zip(a, b) if abs(x - y) < 1e-9),
                "within_0_5": sum(1 for x, y in zip(a, b) if abs(x - y) <= 0.5 + 1e-9),
            }

    self_pref = {}
    for j in judges:
        own = matrix[j][j]["mean"]
        others = [matrix[k][j]["mean"] for k in judges
                  if k != j and matrix[k][j]["mean"] is not None]
        self_pref[j] = {
            "own_mean": own,
            "others_mean": round(sum(others) / len(others), 3) if others else None,
            "delta": round(own - sum(others) / len(others), 3)
            if (own is not None and others) else None,
        }

    out = {
        "generated_at": "2026-10-25",
        "judges": judges,
        "matrix": matrix,
        "pairwise": pairwise,
        "self_preference": self_pref,
    }
    with io.open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = [
        "# A-rel 13 题三判官交叉报告（2026-10-25）",
        "",
        "> 13 题（定义 11、原理 2）× 3 个答案主干；每个判官两次温度取平均。"
        "DeepSeek 判官分数来自 `score_rel_m1s100_*.json`，"
        "Qwen/GLM 判官来自 `m1s100_arel_cross_*.json`。",
        "",
        "## 一、3×3 均值",
        "",
        "| 判官 \\ 答案 | DeepSeek | Qwen | GLM |",
        "|---|---:|---:|---:|",
    ]
    for j in judges:
        cells = []
        for m in MODELS:
            r = matrix[j][m]
            cells.append(f"{r['mean']:.2f} (n={r['n']})" if r["mean"] is not None else "—")
        lines.append(f"| {j} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 二、判官间一致性",
        "",
        "| 判官对 | n | Pearson | Spearman | 平均绝对差 | 完全同分 | 差≤0.5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in pairwise.items():
        lines.append(
            f"| {key} | {r['n']} | {r['pearson']} | {r['spearman']} | "
            f"{r['mean_abs_diff']} | {r['exact']} | {r['within_0_5']} |")
    lines += [
        "",
        "## 三、自偏检查",
        "",
        "| 判官 | 给自己答案 | 其他判官均值 | 差 |",
        "|---|---:|---:|---:|",
    ]
    for j in judges:
        r = self_pref[j]
        own = f"{r['own_mean']:.2f}" if r["own_mean"] is not None else "—"
        oth = f"{r['others_mean']:.2f}" if r["others_mean"] is not None else "—"
        d = f"{r['delta']:+.3f}" if r["delta"] is not None else "—"
        lines.append(f"| {j} | {own} | {oth} | {d} |")
    lines += [
        "",
        "## 四、读法",
        "",
        "- 若 DeepSeek 列在 Qwen/GLM 判官下仍最高，4.92 不全是判官自偏。",
        "- 若 DeepSeek 只在 DeepSeek 判官下最高，其他判官下回落，则自偏成立。",
        "- 13 题、1–5 分，单题 0.5 分的差不要过度解释。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"写出 {OUT_JSON} 与 {OUT_MD}")


if __name__ == "__main__":
    main()
