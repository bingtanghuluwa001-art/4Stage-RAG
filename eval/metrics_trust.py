"""Trust metrics: citation accuracy and confidence calibration."""
import argparse
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml

from eval.score_em import score_em

EVAL_SET = os.path.join(HERE, "question_bank", "paper_eval_set.yaml")

_CONF_PAT = re.compile(r"总体置信度：([高中低])")


def parse_confidence(answer: str) -> str | None:
    m = _CONF_PAT.search(answer or "")
    return m.group(1) if m else None


def ref_acc_c(answers, q_by_id):
    
    n = hit = 0
    for it in answers:
        q = q_by_id.get(it["id"])
        if not q or q.get("class") != "C":
            continue
        n += 1
        a = it.get("answer", "") or ""
        gold_ids = q.get("gold", {}).get("graph_ids", [])
        if not gold_ids:
            continue
        
        refs = re.findall(r"\[\[diagnostics/([^\]]+)\]\]", a)
        
        gold_short = {g.split("diagnostics/")[-1] for g in gold_ids}
        if any(any(g in r or r in g for g in gold_short) for r in refs):
            hit += 1
    return {"n": n, "hit": hit,
            "rate": round(hit / n, 4) if n else None}


def ref_acc_b(answers, q_by_id):
    
    import sqlite3
    from src.utils import Config
    cfg = Config.from_yaml(os.path.join(REPO, "config.yaml"))
    db_path = cfg.data_module.db_path
    n = anchor_hit = 0
    for it in answers:
        q = q_by_id.get(it["id"])
        if not q or q.get("class") != "B":
            continue
        n += 1
        a = it.get("answer", "") or ""
        anchors = re.findall(r"数据表: (\w+) \| ([^\]\s]+)", a)
        if not anchors:
            continue
        expected = q.get("expected", [])
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        except Exception:
            continue
        try:
            for tbl, key in anchors[:3]:
                try:
                    cur = conn.execute(f"SELECT * FROM {tbl}")
                    rows = cur.fetchall()
                except Exception:
                    continue
                
                for row in rows:
                    vals = [str(v) for v in row]
                    if key in vals and any(str(e) in vals for e in expected):
                        anchor_hit += 1
                        break
        finally:
            conn.close()
    return {"n": n, "anchor_hit": anchor_hit}


def faithfulness(answers, q_by_id):
    
    import pickle
    meta_path = os.path.join(REPO, "data", "page_meta.pkl")
    if not os.path.exists(meta_path):
        return {"error": "page_meta.pkl 缺失"}
    with open(meta_path, "rb") as f:
        page_meta = pickle.load(f)

    
    
    
    
    
    
    
    def _norm_num(s):
        return (s.replace(".0", "").replace("~", "-").replace("～", "-")
                .replace(" ", ""))

    def _text_hit(gold_text, page_text):
        if not gold_text:
            return False
        
        
        for seg in re.split(r"[；;，,]", gold_text):
            seg = seg.strip()
            if not seg:
                continue
            if _seg_hit(seg, page_text):
                return True
        return False

    def _seg_hit(seg, page_text):
        if seg in page_text:
            return True
        g = _norm_num(seg)
        p = _norm_num(page_text)
        if g and g in p:
            return True
        
        
        
        nums = re.findall(
            r"\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)"
            r"|\d+(?:\.\d+)?\s*(?:%|℃|°|度|kg|MPa|h|分钟|小时|cm|mm|粒|g/100g|PPM)", seg)
        if nums:
            
            g_nums = [re.sub(r"[^0-9.]", "", x).rstrip(".") for x in nums]
            p_text = _norm_num(page_text)
            return all((n.rstrip("0") if "." in n else n) in p_text
                       for n in g_nums)
        return False

    a_n = a_hit = 0
    
    
    AUTHOR_RE = re.compile(r"[（(]([一-龥]{2,4})(?:等)?[\s，,]*20\d{2}|[（(]([一-龥]{2,4})[\s，,]+[一-龥]{2,8}")
    
    
    
    
    
    has_kb_refs = any(
        r in page_meta
        for it in answers
        if q_by_id.get(it["id"], {}).get("class") == "A"
        for r in re.findall(r"\[\[([^\]]+)\]\]", it.get("answer", "") or ""))
    use_fallback = has_kb_refs
    for it in answers:
        q = q_by_id.get(it["id"])
        if not q or q.get("class") != "A" or q.get("judge_mode") == "relevance":
            continue
        a = it.get("answer", "") or ""
        refs = re.findall(r"\[\[([^\]]+)\]\]", a)
        authors = [x for tup in AUTHOR_RE.findall(a) for x in tup if x]
        std_ids = re.findall(r"STD-[\w\-/]{4,18}", a)
        books = re.findall(r"《([^》]{2,20})》", a)
        if not refs and not authors and not std_ids and not books:
            continue
        a_n += 1
        gold = q.get("gold", {})
        gtext = gold.get("text", "")
        supported = False
        for r in refs[:5]:
            meta = page_meta.get(r, {})
            full = meta.get("full_text", "") or ""
            if _text_hit(gtext, full):
                supported = True
                break
        
        
        if not supported and authors and use_fallback:
            for au in authors[:3]:
                if not au:
                    continue
                for pid, meta in page_meta.items():
                    full = meta.get("full_text", "") or ""
                    if au not in full:
                        continue
                    if _text_hit(gtext, full):
                        supported = True
                        break
                if supported:
                    break
        
        if not supported and std_ids and use_fallback:
            for gid in std_ids[:3]:
                for pid, meta in page_meta.items():
                    full = meta.get("full_text", "") or ""
                    if gid not in full:
                        continue
                    if _text_hit(gtext, full):
                        supported = True
                        break
                if supported:
                    break
        
        if not supported and books and use_fallback:
            for bk in books[:3]:
                for pid, meta in page_meta.items():
                    full = meta.get("full_text", "") or ""
                    title = meta.get("title", "") or ""
                    if bk not in pid and bk not in title and bk not in full[:2000]:
                        continue
                    if _text_hit(gtext, full):
                        supported = True
                        break
                if supported:
                    break
        if supported:
            a_hit += 1

    
    b = ref_acc_b(answers, q_by_id)
    
    c = ref_acc_c(answers, q_by_id)
    
    n_wikilink = sum(1 for it in answers
                     if re.search(r"\[\[", it.get("answer", "") or ""))
    return {
        "A_ref_support": {"n": a_n, "hit": a_hit,
                          "rate": round(a_hit / a_n, 4) if a_n else None},
        "B_row_anchor": b,
        "C_ref_acc": c,
        "n_answers_with_wikilink": n_wikilink,
        "note": "无 wikilink 引用的系统（base_llm/text2sql）忠实度口径 = 0",
    }


def calibration(answers, q_by_id):
    
    bins = {"高": {"n": 0, "ok": 0}, "中": {"n": 0, "ok": 0},
            "低": {"n": 0, "ok": 0}, "无": {"n": 0, "ok": 0}}
    conf_map = {"高": 1.0, "中": 0.7, "低": 0.4, "无": None}
    for it in answers:
        q = q_by_id.get(it["id"])
        if not q or q.get("class") not in ("A", "B"):
            continue
        if q.get("judge_mode") == "relevance":
            continue
        a = it.get("answer", "") or ""
        lv = parse_confidence(a) or "无"
        ok = False
        if q.get("class") == "A":
            ok = score_em(a, q.get("gold") or {})
        else:
            exp = q.get("expected") or []
            ok = bool(exp) and score_em(a, {"expected": exp})
        bins[lv]["n"] += 1
        bins[lv]["ok"] += int(ok)
    
    rows = []
    ece_n = 0
    ece_sum = 0.0
    for lv in ("高", "中", "低"):
        b = bins[lv]
        if not b["n"]:
            continue
        acc = b["ok"] / b["n"]
        p = conf_map[lv]
        rows.append({"level": lv, "n": b["n"], "accuracy": round(acc, 4),
                     "conf": p, "gap": round(abs(p - acc), 4)})
        ece_n += b["n"]
        ece_sum += b["n"] * abs(p - acc)
    ece = ece_sum / ece_n if ece_n else None
    return {"bins": bins, "rows": rows, "ece": round(ece, 4) if ece else None,
            "n_confident": sum(b["n"] for b in bins.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = yaml.safe_load(io.open(EVAL_SET, encoding="utf-8")) or {}
    q_by_id = {q["id"]: q for q in data.get("items", [])}
    answers = json.load(io.open(args.answers, encoding="utf-8"))["items"]

    result = {
        "faithfulness": faithfulness(answers, q_by_id),
        "C_ref_acc": ref_acc_c(answers, q_by_id),
        "B_row_anchor": ref_acc_b(answers, q_by_id),
        "calibration": calibration(answers, q_by_id),
    }
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
