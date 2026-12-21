"""Analyze M1 100-item scoring results across three backbone models."""
import io
import json
import os
import sys
from itertools import combinations
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

MODELS = ["deepseek", "qwen", "glm"]
SCORE = "eval/results/score_m1s100_{}.json"
REL = "eval/results/score_rel_m1s100_{}.json"
CROSS = {
    "qwen": "eval/results/m1s100_c_cross_qwen.json",
    "glm": "eval/results/m1s100_c_cross_glm.json",
}
OUT_JSON = "eval/results/m1s100_analysis.json"
OUT_MD = "eval/results/m1s100_report.md"
EXPECTED = {"A_param": 19, "B": 42, "C": 15, "D": 11}


def load(p):
    return json.load(io.open(p, encoding="utf-8"))


def item_maps(items):
    a = {x["id"]: x.get("verdict") == "EM"
         for x in items
         if x.get("class") == "A" and x.get("verdict") in ("EM", "miss")}
    b = {x["id"]: x.get("verdict") == "EM"
         for x in items
         if x.get("class") == "B" and x.get("verdict") in ("EM", "miss")}
    c = {x["id"]: bool(x["verdict"].get("hit@1"))
         for x in items
         if x.get("class") == "C" and isinstance(x.get("verdict"), dict)}
    c3 = {x["id"]: bool(x["verdict"].get("hit@3"))
          for x in items
          if x.get("class") == "C" and isinstance(x.get("verdict"), dict)}
    d = {x["id"]: x.get("verdict") in ("correct_refusal", "correct_presented")
         for x in items
         if x.get("class") == "D" and isinstance(x.get("verdict"), str)}
    return a, b, c, c3, d


def summarize(items, rel_mean=None):
    a, b, c, c3, d = item_maps(items)
    return {
        "A_param": {"n": len(a), "correct": sum(a.values()),
                    "rate": sum(a.values()) / len(a) if a else None},
        "B": {"n": len(b), "correct": sum(b.values()),
              "rate": sum(b.values()) / len(b) if b else None},
        "C": {"n": len(c), "hit@1": sum(c.values()),
              "hit@1_rate": sum(c.values()) / len(c) if c else None,
              "hit@3": sum(c3.values()),
              "hit@3_rate": sum(c3.values()) / len(c3) if c3 else None},
        "D": {"n": len(d), "correct": sum(d.values()),
              "rate": sum(d.values()) / len(d) if d else None},
        "A_rel": rel_mean,
    }


def mcnemar(base, other):
    ids = sorted(set(base) & set(other))
    n10 = sum(1 for i in ids if base[i] and not other[i])
    n01 = sum(1 for i in ids if not base[i] and other[i])
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        try:
            from scipy.stats import binomtest
            p = float(binomtest(n10, n, 0.5).pvalue)
        except Exception:
            k = min(n10, n01)
            p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    agree = (sum(1 for i in ids if base[i] == other[i]) / len(ids)) if ids else None
    return {
        "n": len(ids), "n10": n10, "n01": n01, "p": p, "agreement": agree,
        "ids_n10": [i for i in ids if base[i] and not other[i]],
        "ids_n01": [i for i in ids if not base[i] and other[i]],
    }


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    a = sum(1 for x, y in pairs if x and y)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if not x and y)
    d = n - a - b - c
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else None


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "—"


def main():
    summaries = {}
    maps = {}
    for m in MODELS:
        p = SCORE.format(m)
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺 {p}；先跑 judge_answers.py")
        items = load(p)["items"]
        rel_mean = None
        rp = REL.format(m)
        if os.path.exists(rp):
            rel_mean = load(rp).get("summary", {}).get("mean")
        summaries[m] = summarize(items, rel_mean)
        maps[m] = item_maps(items)
        counts = {k: summaries[m][k]["n"] for k in ("A_param", "B", "C", "D")}
        bad = {k: (counts[k], v) for k, v in EXPECTED.items() if counts[k] != v}
        if bad:
            print(f"警告 {m} 计数不符: {bad}")

    mcn = {"A_param": {}, "B": {}}
    for cls in ("A_param", "B"):
        idx = 0 if cls == "A_param" else 1
        for m in ("qwen", "glm"):
            mcn[cls][f"{m}_vs_deepseek"] = mcnemar(
                maps["deepseek"][idx], maps[m][idx])

    judge_maps = {"deepseek": {m: maps[m][2] for m in MODELS}}
    cross_meta = {}
    for j, p in CROSS.items():
        if not os.path.exists(p):
            continue
        cross = load(p)
        jm = {}
        for x in cross.get("items", []):
            jm.setdefault(x["model"], {})[x["id"]] = bool(x["hit@1"])
        judge_maps[j] = jm
        cross_meta[j] = cross.get("meta", {})

    judges = [j for j in ("deepseek", "qwen", "glm") if j in judge_maps]
    if len(judges) >= 2:
        matrix = {}
        for j in judges:
            matrix[j] = {}
            for m in MODELS:
                vals = judge_maps[j].get(m, {})
                hit = sum(1 for v in vals.values() if v)
                matrix[j][m] = {
                    "n": len(vals),
                    "hit@1": hit,
                    "rate": hit / len(vals) if vals else None,
                }
        pairwise = {}
        for j1, j2 in combinations(judges, 2):
            pairs = []
            for m in MODELS:
                a = judge_maps[j1].get(m, {})
                b = judge_maps[j2].get(m, {})
                for i in sorted(set(a) & set(b)):
                    pairs.append((a[i], b[i]))
            pairwise[f"{j1}_vs_{j2}"] = {
                "n": len(pairs),
                "agreement": (sum(1 for x, y in pairs if x == y) / len(pairs)
                              if pairs else None),
                "kappa": kappa(pairs),
            }
        self_pref = {}
        for j in judges:
            own = matrix[j][j]["rate"]
            others = [matrix[k][j]["rate"] for k in judges
                      if k != j and matrix[k][j]["rate"] is not None]
            self_pref[j] = {
                "own_rate": own,
                "others_mean": (sum(others) / len(others)) if others else None,
                "delta": (own - sum(others) / len(others))
                         if (own is not None and others) else None,
            }
        cross_out = {
            "status": "run" if len(judges) == len(MODELS) else "partial",
            "judges": judges,
            "meta": cross_meta,
            "matrix": matrix,
            "pairwise": pairwise,
            "self_preference": self_pref,
        }
    else:
        cross_out = {"status": "not_run"}

    out = {
        "generated_at": "2026-10-25",
        "models": summaries,
        "mcnemar": mcn,
        "cross_judge": cross_out,
    }
    with io.open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = [
        "# M1 100 题三主干判分报告（2026-10-25）",
        "",
        "> 数据：`eval/results/m1s100_ours_{deepseek,qwen,glm}.json`；"
        "题集 `.scratch/m1_sensitivity_100_prop_v1_20261019.yaml`。"
        "A 参数 19 + B 42 为主判据，C 15 + D 11 只作描述。",
        "",
        "## 一、结果表",
        "",
        "| 模型 | A 参数 EM (19) | B EM (42) | C hit@1 (15) | D 正确 (11) | A-rel (13) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        s = summaries[m]
        rel = f"{s['A_rel']:.2f}" if s["A_rel"] is not None else "—"
        lines.append(
            f"| {m} | {s['A_param']['correct']}/{s['A_param']['n']} "
            f"({pct(s['A_param']['correct'], s['A_param']['n'])}) | "
            f"{s['B']['correct']}/{s['B']['n']} "
            f"({pct(s['B']['correct'], s['B']['n'])}) | "
            f"{s['C']['hit@1']}/{s['C']['n']} "
            f"({pct(s['C']['hit@1'], s['C']['n'])}) | "
            f"{s['D']['correct']}/{s['D']['n']} "
            f"({pct(s['D']['correct'], s['D']['n'])}) | {rel} |"
        )
    lines += [
        "",
        "## 二、配对 McNemar",
        "",
        "n10 为 DeepSeek 对而对照主干错，n01 为 DeepSeek 错而对照主干对；"
        "p 为双侧精确检验，探索性，不做多重比较校正。",
        "",
        "| 比较 | 类 | n | n10 | n01 | p | 一致率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"A_param": "A 参数", "B": "B"}
    for cls in ("A_param", "B"):
        for key, r in mcn[cls].items():
            m = key.split("_")[0]
            lines.append(
                f"| {m} vs DeepSeek | {labels[cls]} | {r['n']} | {r['n10']} | "
                f"{r['n01']} | {r['p']:.4g} | {pct(round((r['agreement'] or 0)*r['n']), r['n'])} |"
            )
    lines += ["", "### 分歧题", ""]
    for cls in ("A_param", "B"):
        for key, r in mcn[cls].items():
            m = key.split("_")[0]
            if r["ids_n10"] or r["ids_n01"]:
                lines.append(
                    f"- {m} vs DeepSeek，{labels[cls]}，"
                    f"DS 对而 {m} 错 {r['ids_n10'] or '无'}；"
                    f"DS 错而 {m} 对 {r['ids_n01'] or '无'}。")
            else:
                lines.append(f"- {m} vs DeepSeek，{labels[cls]}，无分歧。")
    lines += ["", "### 各模型错题", ""]
    for m in MODELS:
        a, b, c, _c3, d = maps[m]
        am = [i for i in sorted(a) if not a[i]]
        bm = [i for i in sorted(b) if not b[i]]
        cm = [i for i in sorted(c) if not c[i]]
        dm = [i for i in sorted(d) if not d[i]]
        lines.append(
            f"- {m}: A 参数 {am or '无'}；B {bm or '无'}；"
            f"C hit@1 {cm or '无'}；D {dm or '无'}。")
    lines += ["", "## 三、C 类交叉判分", ""]
    if cross_out["status"] in ("run", "partial"):
        judges = cross_out["judges"]
        lines += [
            "### 3×3 hit@1 矩阵",
            "",
            "| 判官 \\ 答案 | DeepSeek | Qwen | GLM |",
            "|---|---:|---:|---:|",
        ]
        for j in judges:
            cells = []
            for m in MODELS:
                r = cross_out["matrix"][j].get(m, {})
                if r.get("n"):
                    cells.append(f"{r['hit@1']}/{r['n']} ({pct(r['hit@1'], r['n'])})")
                else:
                    cells.append("—")
            lines.append(f"| {j} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "### 判官一致性",
            "",
            "| 判官对 | n | 一致率 | κ |",
            "|---|---:|---:|---:|",
        ]
        for key, r in cross_out["pairwise"].items():
            k = f"{r['kappa']:.3f}" if r["kappa"] is not None else "—"
            lines.append(
                f"| {key} | {r['n']} | "
                f"{pct(round((r['agreement'] or 0) * r['n']), r['n'])} | {k} |")
        lines += [
            "",
            "### 自偏检查",
            "",
            "| 判官 | 给自己答案的 hit@1 | 其他判官均值 | 差 |",
            "|---|---:|---:|---:|",
        ]
        for j in judges:
            r = cross_out["self_preference"][j]
            cell = cross_out["matrix"][j][j]
            own = pct(cell["hit@1"], cell["n"]) if cell["n"] else "—"
            oth = f"{100 * r['others_mean']:.1f}%" if r["others_mean"] is not None else "—"
            d = f"{100 * r['delta']:+.1f}pp" if r["delta"] is not None else "—"
            lines.append(f"| {j} | {own} | {oth} | {d} |")
        lines += ["", "每格 15 题，1 题约 6.7 个百分点；κ 比分数差更有信息量。"]
    else:
        lines.append("交叉判分未跑。")
    lines += [
        "",
        "## 四、边界",
        "",
        "- C 15、D 11 样本不足，只作描述，不做显著性。",
        "- A-rel 13 题已跑，只作描述；与主表 A-rel 120 题不可比。",
        "- 本子集只有 Ours，没有对照系统，不支持六系统排序的模型无关性。",
        "- C 判分固定为 DeepSeek；交叉判分只作判官稳健性检查。",
        "- 答案文件 `meta.date` 为旧字段 2026-08-25，实际落盘 2026-10-19；"
        "以 `m1s100_manifest.json` 为准。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"写出 {OUT_JSON} 与 {OUT_MD}")


if __name__ == "__main__":
    main()
