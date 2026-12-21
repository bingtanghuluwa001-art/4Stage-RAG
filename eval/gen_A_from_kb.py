"""A-class question-bank generation toolchain."""

import argparse
import difflib
import io
import os
import pickle
import random
import re
import sqlite3
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml


env_file = os.path.join(REPO, ".env")
if os.path.exists(env_file):
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        for line in io.open(env_file, encoding="utf-8").read().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()

_cfg_path = os.path.join(REPO, "config.yaml")
if not os.path.exists(_cfg_path):
    _cfg_path = os.path.join(REPO, "config.example.yaml")
CFG = yaml.safe_load(io.open(_cfg_path, encoding="utf-8"))
META_PATH = os.path.join(REPO, "data", "page_meta.pkl")
DB_PATH = os.path.join(REPO, "data", "baijiu_prod.db")
GOLDEN_SET = os.path.join(HERE, "golden_set.yaml")
OUT_DIR = os.path.join(HERE, "question_bank")


QUOTA = {"param": 180, "definition": 80, "principle": 40}
SAMPLE_QUOTA = {"param": 10, "definition": 5, "principle": 5}
PAGE_CAP = {"param": 20, "definition": 6, "principle": 4}   

FUZZY_WORDS = ("佳", "为宜", "为佳", "左右", "最大", "最小", "目标", "底线", "最佳")
DESCRIPTIVE_WORDS = ("无", "沉淀", "可显", "絮状", "柔熟", "翻花", "顶手", "透心", "表面")
STD_SKIP_PARAM = ("检查频率", "查温间隔")

COND_NOUNS = ("糯高粱", "粳高粱", "红高粱", "车间", "秋冬", "春夏", "主体酒")

COND_SKIP_WORDS = ("目标", "佳", "为佳", "左右", "实际", "触发", "前提", "过低", "以佳")


FAMILY_KWS = ("温差", "压力", "温度", "时间", "水分", "比例", "厚度", "湿度",
              "重量", "酒度", "粮层", "间隔", "酒头", "酒尾")

UNITS = ["MPa/min", "g/100g", "kg/吊", "℃/h", "%vol", "MPa", "mmol", "PPM", "ppm",
         "分钟", "小时", "kg", "cm", "mm", "min", "%", "℃", "°", "个", "格", "粒",
         "处", "天", "A", "米", "h"]
UNIT_RE = re.compile("|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)))

RANGE_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?:%|℃|°)?\s*[-~—至]\s*(?P<hi>\d+(?:\.\d+)?)\s*")
PLUSMINUS_RE = re.compile(
    r"(?P<base>\d+(?:\.\d+)?)\s*[±±]\s*(?P<delta>\d+(?:\.\d+)?)\s*")
LE_RE = re.compile(r"(?:≤|<=|<|低于|不高于)\s*(?P<v>\d+(?:\.\d+)?)\s*")
GE_RE = re.compile(r"(?:≥|>=|>|以上|不低于)\s*(?P<v>\d+(?:\.\d+)?)\s*")
NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:[-~—至]\d+(?:\.\d+)?)?\s*(?:%|℃|h|min|分钟|天|cm|mm|MPa|kg|A|°|个|格|粒|处|米|PPM|mmol|%vol|g/100g)?")

A_TEMPLATE_TAILS = ("的标准是多少？", "标准是多少？", "标准是什么？", "是多少？",
                    "有什么区别？", "是什么？", "什么原理？")


def norm_text(s):
    return re.sub(r"\s+", "", (s or "").strip().rstrip("？?。"))


def dedup_key(s):
    k = (s or "").strip()
    for tail in A_TEMPLATE_TAILS:
        k = k.replace(tail, "")
    return norm_text(k)



def load_page_meta():
    with open(META_PATH, "rb") as f:
        return pickle.load(f)


def load_std_thresholds():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM std_thresholds")]
    conn.close()
    return rows


def load_golden_set():
    return yaml.safe_load(io.open(GOLDEN_SET, encoding="utf-8")) or []


def build_param_blocklist(golden):
    
    bl = set()
    for q in golden:
        pids = q.get("gold_page_ids") or []
        site = [p for p in pids if p.startswith("site/")]
        if not site or not re.search(r"标准|多少|值", q.get("question", "")):
            continue
        
        qq = q["question"]
        for tail in ("的标准值是多少？", "的标准是多少？", "标准是多少？", "标准值是多少？"):
            qq = qq.replace(tail, "")
        param = re.sub(r"^(泡粮|蒸粮|摊晾加曲|糖化培菌|粮糟混合|发酵|吊酒|糖化)的?", "", qq)
        param = re.sub(r"^\d+[-#]?", "", param)
        if len(param) >= 2:
            for pid in site:
                bl.add((pid, param))
        else:
            print(f"  [WARN] 屏蔽参数提取失败，整页屏蔽: {site} 题 {q['id']}")
            for pid in site:
                bl.add((pid, "*"))
    return bl


def build_term_blocklist(golden, meta):
    
    terms, mech_pages = set(), set()
    for q in golden:
        for pid in (q.get("gold_page_ids") or []):
            if not pid.startswith("concepts/"):
                continue
            title = meta.get(pid, {}).get("title", "")
            if re.search(r"什么是|是什么", q.get("question", "")) and title:
                terms.add(title)
            if re.search(r"为什么|如何|影响|怎么", q.get("question", "")):
                mech_pages.add(pid)
    return terms, mech_pages



def parse_parenthetical(cell):
    
    c = (cell or "").replace("（", "(").replace("）", ")").strip()
    main, conds = c, []
    while True:
        i, j = c.find("("), c.rfind(")")
        if i < 0 or j <= i:
            break
        inside = c[i + 1:j]
        main = (c[:i] + c[j + 1:]).strip()
        if inside:
            conds.append({"cond": inside.strip(), "text": inside.strip()})
        c = main
    return main, conds


def extract_range(token):
    
    t = (token or "").replace("，", ",").strip()
    m = RANGE_RE.search(t)
    if m:
        lo, hi = float(m.group("lo")), float(m.group("hi"))
        rest = t[m.end():]
        um = UNIT_RE.match(rest)
        unit = um.group(0) if um else ""
        return {"lo": lo, "hi": hi, "unit": unit, "text": t}
    m = PLUSMINUS_RE.search(t)
    if m:
        base, delta = float(m.group("base")), float(m.group("delta"))
        rest = t[m.end():]
        um = UNIT_RE.match(rest)
        unit = um.group(0) if um else ""
        return {"lo": round(base - delta, 4), "hi": round(base + delta, 4),
                "unit": unit, "text": t}
    m = LE_RE.search(t)
    if m:
        rest = t[m.end():]
        um = UNIT_RE.match(rest)
        unit = um.group(0) if um else ""
        return {"lo": None, "hi": float(m.group("v")), "unit": unit, "text": t}
    m = GE_RE.search(t)
    if m:
        rest = t[m.end():]
        um = UNIT_RE.match(rest)
        unit = um.group(0) if um else ""
        return {"lo": float(m.group("v")), "hi": None, "unit": unit, "text": t}
    m = re.search(r"(?P<v>\d+(?:\.\d+)?)\s*(?P<u>" + "|".join(
        re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + r")?", t)
    if m:
        return {"lo": float(m.group("v")), "hi": float(m.group("v")),
                "unit": m.group("u") or "", "text": t}
    return None


def parse_site_param_table(page_id, section_content):
    
    rows = []
    for pm, val in re.findall(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", section_content, re.M):
        pm, val = pm.strip(), val.strip()
        if not pm or pm == "参数" or re.match(r"^[-: ]+$", pm) or len(pm) < 2:
            continue
        main, conds = parse_parenthetical(val)
        if not main.strip():
            continue
        
        if not re.search(r"\d", main) or any(w in main for w in DESCRIPTIVE_WORDS):
            continue
        
        tokens = [t.strip() for t in main.split(",") if t.strip()]
        if "/" in pm:
            parts = [p.strip() for p in pm.split("/")]
            if len(parts) == 2 and len(parts[1]) < 3 and len(parts[0]) >= 4:
                parts[1] = parts[0][:-2] + parts[1]
            for idx, p in enumerate(parts):
                tok = tokens[idx] if idx < len(tokens) else tokens[0]
                vals = [v for v in (extract_range(tok),) if v]
                if not vals:
                    continue
                rows.append({"page_id": page_id, "param": p, "main": tok,
                             "conds": [], "values": vals, "std_no": "",
                             "dual": False, "low_quality": False})
            continue
        
        vals = [v for v in (extract_range(t) for t in tokens) if v]
        units = {v["unit"] for v in vals}
        if len(vals) >= 2 and len(units) >= 2:
            rows.append({"page_id": page_id, "param": pm, "main": main,
                         "conds": conds, "values": vals, "std_no": "",
                         "dual": True, "low_quality": False})
            continue
        vals = [v for v in (extract_range(t) for t in tokens) if v]
        if not vals:
            continue
        rows.append({"page_id": page_id, "param": pm, "main": main,
                     "conds": conds, "values": vals, "std_no": "",
                     "dual": len(vals) > 1, "low_quality": bool(re.match(r"^\d", pm))})
    
    for m in re.finditer(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|",
                         section_content, re.M):
        pm = m.group(1).strip()
        for r in rows:
            if r["param"] == pm and not r["std_no"]:
                r["std_no"] = m.group(3).strip()
    return rows


def filter_param_row(row):
    
    if row["dual"] and row["param"] not in ("初蒸保压", "带压蒸粮", "复蒸保压"):
        return "dual_unit"
    if any(w in row["main"] for w in FUZZY_WORDS):
        return "fuzzy"
    if any(k in row["param"] for k in STD_SKIP_PARAM):
        return "std_skip"
    if not row["values"]:
        return "no_value"
    return None



def proc_core(page_id, meta):
    title = meta[page_id].get("title", page_id.split("/")[-1])
    return title.replace("工序", "").strip() or title


def gen_param_easy(meta, blocklist):
    
    cands, seen = [], set()
    for pid in sorted(k for k in meta if k.startswith("site/")):
        sections = meta[pid].get("sections") or []
        for sec in sections:
            if "参数" not in (sec.get("title") or ""):
                continue
            for row in parse_site_param_table(pid, sec.get("content", "")):
                if filter_param_row(row):
                    continue
                if (pid, row["param"]) in blocklist:
                    continue
                core = proc_core(pid, meta)
                key = (pid, row["param"], None)
                if key in seen:
                    continue
                seen.add(key)
                cands.append({
                    "subtype": "param", "difficulty": "easy",
                    "question": f"{core}的{row['param']}标准是多少？",
                    "gold": {"text": row["main"],
                             "groups": [{"param": row["param"],
                                         "values": [dict(v) for v in row["values"]]}]},
                    "evidence": [row["param"]],
                    "gold_page_ids": [pid],
                    "source": "A1-site",
                    "judge_mode": "EM",
                    "source_lineage": {"kb": "page_meta",
                                       "row": f"{pid} {row['param']}",
                                       "std_id": None, "std_check": "none"},
                    "row": row,
                })
                
                for cd in row["conds"]:
                    if any(w in cd["cond"] for w in COND_SKIP_WORDS):
                        continue
                    if not any(n in cd["cond"] for n in COND_NOUNS):
                        continue
                    v = extract_range(cd["cond"])
                    if not v:
                        continue
                    ckey = (pid, row["param"], cd["cond"])
                    if ckey in seen:
                        continue
                    seen.add(ckey)
                    cands.append({
                        "subtype": "param", "difficulty": "easy",
                        "question": f"{cd['cond'].split()[0]}的{row['param']}标准是多少？",
                        "gold": {"text": cd["cond"],
                                 "groups": [{"param": row["param"],
                                             "values": [dict(v)]}]},
                        "evidence": [row["param"]],
                        "gold_page_ids": [pid],
                        "source": "A1-site",
                        "judge_mode": "EM",
                        "source_lineage": {"kb": "page_meta",
                                           "row": f"{pid} {row['param']} ({cd['cond']})",
                                           "std_id": None, "std_check": "none"},
                        "row": row,
                    })
    return cands


def _family_of(param):
    for kw in FAMILY_KWS:
        if kw in param:
            return kw
    return None


def gen_param_hard(meta, blocklist):
    
    rows_by_page = {}
    for pid in sorted(k for k in meta if k.startswith("site/")):
        for sec in (meta[pid].get("sections") or []):
            if "参数" not in (sec.get("title") or ""):
                continue
            for row in parse_site_param_table(pid, sec.get("content", "")):
                if filter_param_row(row) == "fuzzy":
                    continue
                if (pid, row["param"]) in blocklist:
                    continue
                if row["dual"] or row["low_quality"]:
                    continue
                rows_by_page.setdefault(pid, []).append(row)

    cands, seen = [], set()

    def make_pair(ra, pa, rb, pb):
        key = frozenset({(pa, ra["param"]), (pb, rb["param"])})
        if key in seen or pa == pb and ra["param"] == rb["param"]:
            return
        seen.add(key)
        core_a, core_b = proc_core(pa, meta), proc_core(pb, meta)
        cands.append({
            "subtype": "param", "difficulty": "hard",
            "question": (f"{core_a}的{ra['param']}和{core_b}的{rb['param']}"
                         f"标准分别是多少？"),
            "gold": {"text": f"{ra['main']}；{rb['main']}",
                     "groups": [{"param": ra["param"],
                                 "values": [dict(v) for v in ra["values"]]},
                                {"param": rb["param"],
                                 "values": [dict(v) for v in rb["values"]]}]},
            "evidence": [ra["param"], rb["param"]],
            "gold_page_ids": [pa, pb],
            "source": "A1-site",
            "judge_mode": "EM",
            "source_lineage": {"kb": "page_meta",
                               "row": f"{pa} {ra['param']} × {pb} {rb['param']}",
                               "std_id": None, "std_check": "none"},
            "row": {"hard": True},
        })

    
    for pid, rows in rows_by_page.items():
        fam = {}
        for r in rows:
            f = _family_of(r["param"])
            if f:
                fam.setdefault(f, []).append(r)
        for f, grp in fam.items():
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    make_pair(grp[i], pid, grp[j], pid)
    
    by_fam = {}
    for pid, rows in rows_by_page.items():
        for r in rows:
            f = _family_of(r["param"])
            if f:
                by_fam.setdefault(f, []).append((r, pid))
    for f, grp in by_fam.items():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                ra, pa = grp[i]
                rb, pb = grp[j]
                if pa != pb or ra["param"] != rb["param"]:
                    make_pair(ra, pa, rb, pb)
    return cands


def _std_evidence_ok(meta, pid, g):
    
    full = re.sub(r"\s+", "", meta[pid].get("full_text", ""))
    lo, hi = g.get("lo"), g.get("hi")
    if lo is not None and hi is not None and lo != hi:
        if f"{lo:g}-{hi:g}" in full:
            return True
    elif lo is not None:
        if f"{lo:g}" in full:
            return True
    elif hi is not None:
        if f"{hi:g}" in full:
            return True
    param = (g.get("param") or "").replace("（", "(").replace("）", ")")
    core = param.split("(")[0]
    for k in range(6, 2, -1):
        if len(core) >= k and core[-k:] in full:
            return True
    return False


def cross_check_std(row, std_rows):
    
    def _norm_param(p):
        
        return re.sub(r"(不同|检查|·|前缀)", "", p or "").replace("（", "(").replace("）", ")")

    np = _norm_param(row["param"])
    
    wm = re.search(r"([一二三四五])车间", np)
    best, best_ratio = None, 0.0
    for g in std_rows:
        gp = _norm_param(g.get("param") or "")
        if wm:
            cond = (g.get("condition") or "") + gp
            if not re.search(rf"{wm.group(1)}车间", cond):
                continue
        if gp == np or (gp and (gp in np or np in gp)):
            best, best_ratio = g, 1.0
            break
        if gp:
            r = difflib.SequenceMatcher(None, np, gp).ratio()
            if r >= 0.6 and r > best_ratio:
                best, best_ratio = g, r
    if best is None:
        return "none", None
    lo, hi, gunit = best.get("lo"), best.get("hi"), best.get("unit") or ""
    if lo is None and hi is None:
        return "none", best["id"]
    vals = row["values"]
    if not vals:
        return "none", best["id"]
    v = vals[0]
    
    vunit = (v.get("unit") or "").replace("/吊", "")
    gunit = gunit.replace("/吊", "")
    if vunit and gunit and vunit != gunit and not ({vunit, gunit} <= {"min", "分钟"}):
        return "mismatch", best["id"]
    
    a_lo, a_hi = v.get("lo"), v.get("hi")
    b_lo, b_hi = lo, hi
    if a_lo is None and a_hi is None:
        return "none", best["id"]
    a_lo = a_lo if a_lo is not None else -1e18
    a_hi = a_hi if a_hi is not None else 1e18
    b_lo = b_lo if b_lo is not None else -1e18
    b_hi = b_hi if b_hi is not None else 1e18
    intersect = not (a_hi < b_lo or a_lo > b_hi)
    return ("consistent" if intersect else "mismatch"), best["id"]


def gen_param_std_secondary(meta, std_rows):
    
    cands = []
    for g in std_rows:
        if g.get("lo") is None and g.get("hi") is None:
            continue
        if any(k in (g.get("param") or "") for k in STD_SKIP_PARAM):
            continue
        unit = g.get("unit") or ""
        lo, hi = g.get("lo"), g.get("hi")
        if lo is None:
            text, v = f"≤{hi}{unit}", {"lo": None, "hi": hi, "unit": unit}
        elif hi is None:
            text, v = f"≥{lo}{unit}", {"lo": lo, "hi": None, "unit": unit}
        elif lo == hi:
            text, v = f"{lo}{unit}", {"lo": lo, "hi": hi, "unit": unit}
        else:
            text, v = f"{lo}-{hi}{unit}", {"lo": lo, "hi": hi, "unit": unit}
        
        pr = (g.get("page_ref") or "")
        m = re.search(r"site/([\w-]+)", pr)
        if not m:
            continue
        pid = f"site/{m.group(1)}"
        if pid not in meta:
            continue
        if not _std_evidence_ok(meta, pid, g):
            continue  
        param = g["param"]
        core = proc_core(pid, meta)
        
        cond = (g.get("condition") or "").strip()
        param_cond = f"{param}（{cond}）" if cond else param
        
        tok = None
        if lo is not None and hi is not None and lo != hi:
            tok = f"{lo:g}-{hi:g}"
        elif lo is not None:
            tok = f"{lo:g}"
        elif hi is not None:
            tok = f"{hi:g}"
        cands.append({
            "subtype": "param", "difficulty": "easy",
            "question": f"{core}的{param_cond}标准是多少？",
            "gold": {"text": text,
                     "groups": [{"param": param_cond, "values": [dict(v)]}]},
            "evidence": [tok] if tok else [param_cond],
            "gold_page_ids": [pid],
            "source": "A1-std",
            "judge_mode": "EM",
            "source_lineage": {"kb": "std_thresholds", "row": f"std#{g['id']} {param}",
                               "std_id": g["id"], "std_check": "consistent"},
            "row": {"std": True},
        })
    return cands



def parse_definition_section(content):
    
    c = (content or "").strip()
    if not c or c.startswith("|"):
        return None, None  
    paras = [p.strip() for p in re.split(r"\n+", c) if p.strip()]
    if not paras:
        return None, None
    sents = re.split(r"(?<=[。！？])", paras[0])
    sents = [s.strip() for s in sents if s.strip()]
    first = sents[0] if sents else paras[0][:80]
    second = sents[1] if len(sents) > 1 else None
    if len(first) > 150:
        first = first[:150]
    return first, second


def gen_definition(meta, terms_block, mech_pages_block):
    
    def_pages, cands, used = [], [], set()
    for pid, m in meta.items():
        if not pid.startswith("concepts/") or pid in mech_pages_block:
            continue
        title = page_title(meta, pid)
        if title in terms_block:
            continue
        for sec in (m.get("sections") or []):
            if "定义" in (sec.get("title") or ""):
                first, second = parse_definition_section(sec.get("content", ""))
                if first:
                    def_pages.append((pid, title, first, second))
                break

    
    for pid, title, first, _ in def_pages:
        if title in used:
            continue
        used.add(title)
        cands.append({
            "subtype": "definition", "difficulty": "easy",
            "question": f"什么是{title}？",
            "gold": {"text": first},
            "evidence": [title],
            "gold_page_ids": [pid],
            "source": "A2-concept",
            "judge_mode": "relevance",
            "source_lineage": {"kb": "page_meta", "row": f"{pid} 定义节首句"},
        })
    
    for pid, title, _, second in def_pages:
        if second and len(second) >= 15:
            cands.append({
                "subtype": "definition", "difficulty": "easy",
                "question": f"{title}的核心特征是什么？",
                "gold": {"text": second},
                "evidence": [title],
                "gold_page_ids": [pid],
                "source": "A2-concept",
                "judge_mode": "relevance",
                "source_lineage": {"kb": "page_meta", "row": f"{pid} 定义节次句"},
            })
    
    by_id = {pid: t for pid, t, _, _ in def_pages}
    pairs = set()
    for pid, _, _, _ in def_pages:
        for rel in (meta[pid].get("related_ids") or []):
            r = rel.strip().replace("[[", "").replace("]]", "").split("/")[-1]
            rpid = f"concepts/{r}" if not r.startswith("concepts") else r
            if rpid in by_id and rpid != pid:
                pairs.add(frozenset({pid, rpid}))
    tag_pages = {}
    for pid, _, _, _ in def_pages:
        for t in (meta[pid].get("tags") or []):
            tag_pages.setdefault(t, []).append(pid)
    for ps in tag_pages.values():
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pairs.add(frozenset({ps[i], ps[j]}))
    first_of = {pid: first for pid, _, first, _ in def_pages}
    for pair in sorted(pairs):
        pa, pb = tuple(pair)
        title_a, title_b = by_id[pa], by_id[pb]
        if title_a in terms_block or title_b in terms_block:
            continue
        cands.append({
            "subtype": "definition", "difficulty": "hard",
            "question": f"{title_a}和{title_b}有什么区别？",
            "gold": {"text": f"{title_a}: {first_of[pa][:60]}；{title_b}: {first_of[pb][:60]}"},
            
            "evidence": [first_of[pa][:12], first_of[pb][:12]],
            "gold_page_ids": [pa, pb],
            "source": "A2-concept",
            "judge_mode": "relevance",
            "source_lineage": {"kb": "page_meta", "row": f"{pa} × {pb}"},
        })
    return cands



MECH_TITLE_KWS = ("机理", "原理", "为什么", "机制", "调控", "生产实践", "影响",
                  "作用", "如何", "方法", "流程", "特点", "优势", "意义")


def page_title(meta, pid):
    
    return (meta[pid].get("title") or pid.split("/")[-1]).strip()


def collect_mech_sections(meta, mech_pages_block):
    out = []
    for pid, m in meta.items():
        if not pid.startswith("concepts/") or pid in mech_pages_block:
            continue
        for sec in (m.get("sections") or []):
            t = sec.get("title") or ""
            if any(k in t for k in MECH_TITLE_KWS):
                out.append((pid, page_title(meta, pid), t, sec.get("content", "")))
    return out


def _clean_statement(s):
    
    lines = []
    for l in s.splitlines():
        l = re.sub(r"^\s*[>*-•]\s*?", "", l)
        l = re.sub(r"^\s*[>*-•]\s*?", "", l)  
        l = l.replace("**", "").replace("`", "")
        l = re.sub(r"\[\[?[^\]]*\]\]?", "", l)  
        if l.strip():
            lines.append(l.strip())
    t = "".join(lines)
    t = re.sub(r"\s+", "", t).rstrip("→。；")
    if len(t) > 110:
        cut = t[:110]
        end = cut.rfind("。")
        t = cut[:end + 1] if end > 20 else cut
    return t


def rule_extract_statements(pid, title, sec_title, content):
    
    clean = "\n".join(l for l in (content or "").splitlines()
                      if not re.match(r"^\s*#+", l) and not l.strip().startswith("|"))
    sents = re.split(r"(?<=[。！？])", clean)
    out = []
    for s in sents:
        t = _clean_statement(s)
        if not t or len(t) > 110 or len(t) < 8:
            continue
        if re.match(r"^(与|的|等|而|并|从|由|或|即|但)", t):
            continue  
        if re.search(r"导致|使|从而|因为|因此|引发|造成|可以|用于|利于|有助于|抑制|"
                     r"促进|影响|降低|提高|能够|说明|保持|实现|反映|判断|区分|保证|"
                     r"避免|通过|利用|发挥|决定|控制|维持", t):
            out.append({"page_id": pid, "section": sec_title,
                        "statement": t, "effect": t[:40]})
    return out


def _principle_question(title, sec_title):
    
    t = re.sub(r"[（(][^（()]*?(?:等|团队)\s*\d{4}[）)]$", "", sec_title).strip()
    if re.search(r"为什么|如何|怎么|能否|是否|什么|为何", t):
        return t.rstrip("?？") + "？"
    if t.startswith(("与", "和", "的")):
        return f"{title}{t.lstrip('的与和')}是什么？"
    return f"{title}的{t}是什么？"


def gen_principle(meta, mech_pages_block, use_llm):
    
    cands, seen_q = [], set()
    for pid, title, sec_title, content in collect_mech_sections(meta, mech_pages_block):
        stmts = rule_extract_statements(pid, title, sec_title, content)
        if not stmts:
            continue
        question = _principle_question(title, sec_title)
        if question not in seen_q:
            seen_q.add(question)
            gold_text = stmts[0]["statement"]
            cands.append({
                "subtype": "principle", "difficulty": "easy",
                "question": question,
                "gold": {"text": gold_text},
                "evidence": [gold_text[:12]],
                "gold_page_ids": [pid],
                "source": "A3-principle",
                "judge_mode": "relevance",
                "source_lineage": {"kb": "page_meta", "row": f"{pid} {sec_title}"},
            })
        
        if len(stmts) >= 2 and not re.search(r"为什么|如何|怎么|能否|是否|什么|为何", sec_title):
            st = stmts[1]
            q2 = f"{title}的{sec_title}具体是怎么做的？"
            if q2 in seen_q:
                continue
            seen_q.add(q2)
            cands.append({
                "subtype": "principle", "difficulty": "easy",
                "question": q2,
                "gold": {"text": st["statement"]},
                "evidence": [st["statement"][:12]],
                "gold_page_ids": [pid],
                "source": "A3-principle",
                "judge_mode": "relevance",
                "source_lineage": {"kb": "page_meta", "row": f"{pid} {sec_title}"},
            })
    return cands



def sample_quotas(cands, quota, page_cap, seed):
    
    by_page = {}
    for c in cands:
        by_page.setdefault(c["gold_page_ids"][0], []).append(c)
    rng = random.Random(seed)
    pages = sorted(by_page)
    picked, counts = [], {}
    for p in pages:
        rng.shuffle(by_page[p])
    idx = {p: 0 for p in pages}
    remaining = quota
    while remaining > 0 and any(idx[p] < len(by_page[p]) for p in pages):
        progressed = False
        for p in pages:
            if counts.get(p, 0) >= page_cap or idx[p] >= len(by_page[p]):
                continue
            picked.append(by_page[p][idx[p]])
            idx[p] += 1
            counts[p] = counts.get(p, 0) + 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return picked, {"quota": quota, "picked": len(picked),
                    "gap": max(0, quota - len(picked)),
                    "by_page": counts}


def dedup_vs_golden(cand, golden_norms):
    nq = dedup_key(cand["question"])
    for g in golden_norms:
        if difflib.SequenceMatcher(None, nq, dedup_key(g)).ratio() >= 0.85:
            return g
    return None



LLM_REWRITE_MODEL = "deepseek-v4-flash"

A_FEW_SHOT = (
    "改写示例（保持简短、车间口语、问句结尾）:\n"
    "「泡粮的浸泡时间标准是多少？」→「泡粮浸泡时间标准多少」\n"
    "「蒸粮的排水压力和排水时间标准分别是多少？」→「排水压力时间标准多少」\n"
    "「泡粮桶间温差和箱床内各点温差的标准分别是多少？」→「两处温差标准分别多少」\n"
    "「什么是乙乳比？」→「乙乳比是啥」\n"
    "「粳高粱粮层和糯高粱粮层有什么区别？」→「粳糯高粱粮层有啥区别」\n"
    "「生态洞酿的恒温恒湿原理是什么？」→「洞酿为啥能恒温」\n"
)
A_SYSTEM = (
    "你是白酒酿造车间的一线师傅。把给定的问句改写成口语化短问句（≤25字），"
    "保留车间常用叫法。硬性要求：1) 不得改动任何数字、单位、符号"
    "（如 60-85℃、14±4h、≤3℃、0.5±0.2%、g/100g）；"
    "2) 不得改动专业术语与参数名（如 泡粮水温/浸泡时间/乙乳比/糊化度/粮层）；"
    "3) 对比题必须保留全部对比对象（两个参数名或术语都要保留）；"
    "4) 每句单独成行输出，顺序与输入一致；5) 不要编号、不要解释、不要引号。"
)


def llm_rewrite(questions, model_cfg):
    from openai import OpenAI
    import httpx
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or model_cfg.get("api_key"),
                    base_url=model_cfg.get("base_url", "https://api.deepseek.com"),
                    timeout=httpx.Timeout(60.0, connect=10.0), max_retries=1)
    out, batch = [], []
    for q in questions:
        batch.append(q)
        if len(batch) >= 15:
            out += _rewrite_batch(client, batch, model_cfg)
            batch = []
    if batch:
        out += _rewrite_batch(client, batch, model_cfg)
    return out


def _rewrite_batch(client, batch, model_cfg, max_tokens=4000):
    lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(batch))
    try:
        resp = client.chat.completions.create(
            model=LLM_REWRITE_MODEL,
            messages=[
                {"role": "system", "content": A_SYSTEM + "\n" + A_FEW_SHOT},
                {"role": "user", "content": lines},
            ],
            temperature=0.3, max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        text = msg.content or ""
        if not text and getattr(msg, "reasoning_content", ""):
            print("  [LLM] 推理耗尽预算未产出正文，本批回退模板版")
            return batch
        rewritten = [ln.strip().rstrip("？?。") for ln in text.splitlines()
                     if ln.strip() and not re.match(r"^\d+[\.\)、]\s*$", ln.strip())]
        if len(rewritten) == len(batch):
            return rewritten
        print(f"  [LLM] 改写行数不匹配 {len(rewritten)}/{len(batch)}，本批回退模板版")
        return batch
    except Exception as e:
        print(f"  [LLM] 改写失败（{e.__class__.__name__}），本批回退模板版")
        return batch



def extract_numbers(s):
    return sorted(NUM_RE.findall(s or ""))


def verify(cand, meta, std_rows, golden_norms, seen_norms, rewritten):
    
    notes = []
    
    for pid in (cand.get("gold_page_ids") or []):
        if pid not in meta:
            return "reject", [f"gold 页不存在: {pid}"]
    
    row = cand.get("row")
    if row and not row.get("std") and not row.get("hard"):
        std_check, std_id = cross_check_std(row, std_rows)
        if std_check == "mismatch":
            std_name = next((g.get("param") for g in std_rows if g["id"] == std_id), "?")
            cand["manual_review"] = (f"STD 口径不一致: site「{row['param']}」{row['main']} "
                                     f"vs std「{std_name}」#{std_id}（可能为 STD 表缺行或参数名近似错配，人工裁决）")
        elif std_check == "consistent" and cand.get("source_lineage"):
            cand["source_lineage"]["std_id"] = std_id
            cand["source_lineage"]["std_check"] = "consistent"
    
    
    
    full = re.sub(r"\s+", "", " ".join(meta[p].get("full_text", "")
                                       for p in (cand.get("gold_page_ids") or [])))
    full = full.replace("**", "").replace("[[", "").replace("]]", "")  
    gold_text = (cand.get("gold") or {}).get("text", "") or ""
    gold_clean = re.sub(r"\[\[?[^\]]*\]\]?", "", gold_text).replace("**", "")
    evs = [(re.sub(r"\s+", "", ev or "").replace("**", "").replace("[[", "").replace("]]", ""))
           for ev in ((cand.get("evidence") or []) + ([gold_clean[:12]] if gold_clean else []))]
    if not any(ev and ev in full for ev in evs):
        return "reject", [f"evidence 回检失败: {cand.get('evidence')} / {gold_text[:12]}"]
    if rewritten and rewritten != cand["question"]:
        
        n0, n1 = extract_numbers(cand["question"]), extract_numbers(rewritten)
        if n0 and n1 != n0:
            notes.append(f"数字变化 {n0}→{n1}，回退模板版")
            return "revert", notes
        
        params = cand.get("evidence") or []
        lost = [p for p in params if p and p not in rewritten and p not in cand["question"]]
        if lost:
            notes.append(f"参数/术语丢失 {lost}，回退模板版")
            return "revert", notes
        final_q = rewritten
        notes.append("LLM 改写通过")
    else:
        final_q = cand["question"]
    cand["question"] = final_q
    
    
    
    thresh = 0.97 if cand["subtype"] == "param" else 0.85
    nq = dedup_key(final_q)
    for other in golden_norms:
        if difflib.SequenceMatcher(None, nq, dedup_key(other)).ratio() >= thresh:
            return "dup", [f"与存量题「{other}」重复"]
    for other in seen_norms:
        if difflib.SequenceMatcher(None, nq, dedup_key(other)).ratio() >= thresh:
            return "dup", [f"与候选「{other}」重复"]
    seen_norms.add(nq)
    return "pass", notes



def retry_rewrite_main():
    
    path = os.path.join(OUT_DIR, "A_questions.yaml")
    data = yaml.safe_load(io.open(path, encoding="utf-8")) or []
    targets = [q for q in data if q.get("verify", {}).get("status") == "revert"]
    if not targets:
        print("没有 revert 题，无需二次改写")
        return
    print(f"二次改写目标: {len(targets)} 题（批 8，max_tokens 6000，每批重试 2 次）")
    from openai import OpenAI
    import httpx
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY") or CFG.get("llm", {}).get("api_key"),
                    base_url=CFG.get("llm", {}).get("base_url", "https://api.deepseek.com"),
                    timeout=httpx.Timeout(60.0, connect=10.0), max_retries=2)
    done, fail = 0, 0
    for i in range(0, len(targets), 8):
        batch = targets[i:i + 8]
        qs = [q["question"] for q in batch]
        rewritten = _rewrite_batch(client, qs, CFG.get("llm", {}), max_tokens=6000)
        for q, rw in zip(batch, rewritten):
            
            if rw == q["question"]:
                solo = _rewrite_batch(client, [q["question"]], CFG.get("llm", {}),
                                      max_tokens=6000)
                rw = solo[0]
            if rw == q["question"]:
                fail += 1
                continue
            n0, n1 = extract_numbers(q["question"]), extract_numbers(rw)
            if n0 and n1 != n0:
                fail += 1
                continue
            
            if q.get("subtype") == "param":
                evs = [ev for ev in (q.get("evidence") or [])
                       if ev and not re.search(r"[\d]|[-~—≤≥]", ev)]
                if evs and not all(ev in rw for ev in evs):
                    fail += 1
                    continue
            q["question"] = rw
            q["verify"] = {"status": "pass", "notes": ["二次改写通过（retry-rewrite）"]}
            done += 1
    with io.open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    still = sum(1 for q in data if q.get("verify", {}).get("status") == "revert")
    print(f"二次改写完成: 成功 {done} / 仍回退 {still} / 失败 {fail}")



SCHEMA_KEYS = ["id", "category", "subtype", "difficulty", "question", "gold",
               "evidence", "gold_page_ids", "source", "judge_mode",
               "source_lineage", "manual_review", "verify"]


def dump_candidates(cands, path):
    out = []
    for i, c in enumerate(cands, 1):
        cc = {k: v for k, v in c.items() if k != "row"}
        cc["id"] = f"A-{i:03d}"
        cc["category"] = "knowledge"
        cc["verify"] = {"status": cc.pop("status", "pass"),
                        "notes": cc.pop("verify_notes", [])}
        cc["manual_review"] = cc.get("manual_review", False)
        out.append({k: cc.get(k) for k in SCHEMA_KEYS})
    with io.open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)
    return out


def write_review(cands, stats, path, golden_norms):
    lines = ["# A 类题库候选审核表", "",
             f"> 生成时间: 2026-08-23 | 候选 {len(cands)} 题 | 配额达成: {stats}",
             "", "| id | 子类/难度 | 问题 | gold 摘要 | gold 页 | 来源 | 证据闸门 | STD 交叉 | 人工复核 |",
             "|---|---------|------|---------|--------|------|--------|--------|---------|"]
    for i, c in enumerate(cands, 1):
        gl = c.get("source_lineage", {})
        lines.append(f"| A-{i:03d} | {c.get('subtype')}/{c.get('difficulty')} | "
                     f"{c.get('question')} | {(c.get('gold') or {}).get('text', '')[:40]} | "
                     f"{' '.join(c.get('gold_page_ids', []))} | {c.get('source')} | "
                     f"{c.get('verify', {}).get('status', '')} | {gl.get('std_check', '')} | "
                     f"{'⚠️ ' + c['manual_review'] if c.get('manual_review') else ''} |")
    lines += ["", "## 剔除清单", ""]
    lines += [f"- A-{i:03d} {c.get('question')}: {c.get('verify', {}).get('notes', [])}"
              for i, c in enumerate(cands, 1)
              if c.get("verify", {}).get("status") in ("reject", "dup", "revert")]
    with io.open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))



def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sample", type=int, nargs="?", const=20, default=None,
                   help="样张模式：抽样 N 题（默认 20）")
    g.add_argument("--full", action="store_true", help="批量模式：按配额生成 300 题")
    ap.add_argument("--no-llm", action="store_true", help="跳过 LLM 改写")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retry-rewrite", action="store_true",
                    help="对 A_questions.yaml 中 revert 的题二次改写")
    args = ap.parse_args()

    if args.retry_rewrite:
        retry_rewrite_main()
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    print("加载数据 ...")
    meta = load_page_meta()
    std_rows = load_std_thresholds()
    golden = load_golden_set()
    golden_norms = [norm_text(q["question"]) for q in golden]
    print(f"page_meta {len(meta)} 页 | STD {len(std_rows)} 行 | golden {len(golden)} 题")

    
    param_bl = build_param_blocklist(golden)
    terms_bl, mech_bl = build_term_blocklist(golden, meta)
    print(f"屏蔽参数 {len(param_bl)} 个 | 屏蔽术语 {len(terms_bl)} 个 | 屏蔽机理页 {len(mech_bl)} 页")

    
    pool_param = gen_param_easy(meta, param_bl)
    pool_param_hard = gen_param_hard(meta, param_bl)
    pool_std = gen_param_std_secondary(meta, std_rows)
    
    easy_params = {(c["gold_page_ids"][0],
                    (c["gold"]["groups"][0]["param"] if c["gold"]["groups"] else ""))
                   for c in pool_param}
    pool_std = [c for c in pool_std
               if not any(pg == c["gold_page_ids"][0] and p and (
                   p in c["gold"]["groups"][0]["param"]
                   or c["gold"]["groups"][0]["param"] in p)
                   for pg, p in easy_params)]
    pool_def = gen_definition(meta, terms_bl, mech_bl)
    pool_princ = gen_principle(meta, mech_bl, use_llm=not args.no_llm)
    print(f"池: 参数 easy {len(pool_param)} + hard {len(pool_param_hard)}"
          f" + STD 次级 {len(pool_std)} | 定义 {len(pool_def)} | 原理 {len(pool_princ)}")

    if args.full:
        quota = dict(QUOTA)
        
        n_easy = min(len(pool_param), int(quota["param"] * 0.55))
        sel_param_e, r_e = sample_quotas(pool_param, n_easy, PAGE_CAP["param"], args.seed)
        sel_std = pool_std[:min(len(pool_std), quota["param"] - len(sel_param_e))]
        n_hard = max(0, quota["param"] - len(sel_param_e) - len(sel_std))
        sel_param_h, r_h = sample_quotas(pool_param_hard, n_hard,
                                         PAGE_CAP["param"] * 2, args.seed)
        sel_def, r_d = sample_quotas(pool_def, quota["definition"],
                                     PAGE_CAP["definition"], args.seed + 1)
        sel_princ, r_p = sample_quotas(pool_princ, quota["principle"],
                                       PAGE_CAP["principle"], args.seed + 2)
        
        if r_p["gap"] > 0:
            extra_def, r_d2 = sample_quotas(
                [c for c in pool_def if c not in sel_def], r_p["gap"],
                PAGE_CAP["definition"] * 2, args.seed + 3)
            sel_def += extra_def
            r_d = {**r_d, "picked": r_d["picked"] + len(extra_def),
                   "gap": r_d["gap"] - len(extra_def)}
            print(f"  原理缺口 {r_p['gap']} 题由定义池吸收（+{len(extra_def)}）")
        cands = sel_param_e + sel_std + sel_param_h + sel_def + sel_princ
        stats = {"param": {"easy": r_e, "std": len(sel_std), "hard": r_h},
                 "definition": r_d, "principle": r_p}
    else:
        n = args.sample
        sel_param, r_p1 = sample_quotas(pool_param, min(n, len(pool_param)),
                                        PAGE_CAP["param"], args.seed)
        sel_def, r_p2 = sample_quotas(pool_def, min(n, len(pool_def)),
                                      PAGE_CAP["definition"], args.seed + 1)
        sel_princ, r_p3 = sample_quotas(pool_princ, min(n, len(pool_princ)),
                                        PAGE_CAP["principle"], args.seed + 2)
        cands = sel_param[:10] + sel_def[:5] + sel_princ[:5]  
        stats = {"param": r_p1, "definition": r_p2, "principle": r_p3}
    print("采样:", {k: v for k, v in stats.items()})

    
    if not args.no_llm:
        qs = [c["question"] for c in cands]
        rewritten = llm_rewrite(qs, CFG.get("llm", {}))
    else:
        rewritten = [None] * len(cands)

    
    seen_norms = set()
    vstats = {}
    for c, rw in zip(cands, rewritten):
        status, notes = verify(c, meta, std_rows, golden_norms, seen_norms, rw)
        c["status"], c["verify_notes"] = status, notes
        vstats[status] = vstats.get(status, 0) + 1
    print("校验结果:", vstats)

    
    if args.full:
        base = "A_questions"
        
        passed = [c for c in cands if c["status"] in ("pass", "revert")]
        dumped = dump_candidates(passed, os.path.join(OUT_DIR, "A_questions.yaml"))
        print(f"通过集 {len(dumped)} 题 → eval/question_bank/A_questions.yaml")
        dump_candidates(cands, os.path.join(OUT_DIR, "A_candidates.yaml"))
        write_review(cands, stats, os.path.join(OUT_DIR, "A_review.md"), golden_norms)
        print(f"候选 {len(cands)} 题 → A_candidates.yaml + A_review.md")
    else:
        dumped = dump_candidates(cands, os.path.join(OUT_DIR, "A_sample.yaml"))
        print(f"样张 {len(dumped)} 题 → eval/question_bank/A_sample.yaml")
        write_review(cands, stats, os.path.join(OUT_DIR, "A_sample_review.md"), golden_norms)
    print(f"产物目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
