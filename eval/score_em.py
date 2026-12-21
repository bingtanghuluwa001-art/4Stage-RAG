"""Exact-match scorer with value, unit, and interval normalization."""

import re



_UNIT_BASE = {"kg/吊": "kg", "%vol": "%", "℃": "℃", "°": "℃", "度": "℃",
              "min": "min", "分钟": "min", "h": "h", "小时": "h"}



_UNIT_PAT = (r"(kg/吊|%vol|g/100g|MPa/min|℃/h|kg/L|MPa|mmol|PPM|ppm|"
             r"分钟|小时|kg|cm|mm|min|%|℃|°|个|格|粒|处|天|A|米|h|"
             r"[a-zA-Z]+(?:/[a-zA-Z]+)*)")


def _norm_unit(u):
    return _UNIT_BASE.get(u or "", u or "")


def _strip_thousands(text):
    
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text or "")


def _extract_numbers(text):
    
    text = _strip_thousands(text)
    out = []
    pat = re.compile(r"(\d+(?:\.\d+)?)\s*(?:±\s*\d+(?:\.\d+)?)?\s*(" + _UNIT_PAT + ")?")
    for m in pat.finditer(text or ""):
        v = float(m.group(1))
        u = _norm_unit(m.group(2) or "")
        out.append((v, u))
    return out


def _group_hit(group, answer_nums):
    
    for v in group.get("values", []):
        lo, hi = v.get("lo"), v.get("hi")
        unit = _norm_unit(v.get("unit") or "")
        if lo is None and hi is None:
            continue
        if lo is not None and hi is not None:
            rlo, rhi = lo * 0.98, hi * 1.02
        elif lo is not None:
            rlo, rhi = lo * 0.98, None
        else:
            rlo, rhi = None, hi * 1.02
        
        
        
        
        
        
        hit = False
        for av, au in answer_nums:
            if unit and au and au != unit and "/" not in unit:
                continue
            if rlo is not None and rhi is not None:
                if rlo <= av <= rhi:
                    hit = True
                    break
            elif rlo is not None:
                if av >= rlo:
                    hit = True
                    break
            elif rhi is not None:
                if av <= rhi:
                    hit = True
                    break
        if not hit:
            return False
    return True


def _boundary_contained(hay: str, needle: str) -> bool:
    
    i = hay.find(needle)
    while i != -1:
        prev = hay[i - 1] if i > 0 else ""
        nxt = hay[i + len(needle)] if i + len(needle) < len(hay) else ""
        if not prev.isdigit() and not nxt.isdigit() and prev != "[" and nxt != "]":
            
            numbered = nxt in ("、",) or (nxt == "." and hay[max(0, i - 3):i].strip() == "")
            if not numbered:
                return True
        i = hay.find(needle, i + 1)
    return False


def _decimal_places(s: str) -> int:
    
    s = s.lower()
    if "e" in s:
        s = s.split("e", 1)[0]
    return len(s.split(".", 1)[1]) if "." in s else 0


def _expected_hit(expected, answer):
    
    if _boundary_contained(_strip_thousands(answer or ""), str(expected)):
        return True
    s = str(expected)
    if "." not in s and "e" not in s.lower():
        return False                     
    try:
        en = float(expected)
        half_ulp = 0.5 * 10 ** (-_decimal_places(s))
        return any(abs(float(n) - en) < half_ulp + 1e-9
                   for n, _ in _extract_numbers(answer))
    except (ValueError, ZeroDivisionError):
        return False



def score_em(answer: str, gold: dict) -> bool:
    
    if not answer:
        return False
    groups = gold.get("groups") if isinstance(gold, dict) else None
    if groups:
        nums = _extract_numbers(answer)
        if not nums:
            return False
        
        
        if len(groups) >= 2 and len(nums) < len(groups):
            return False
        return all(_group_hit(g, nums) for g in groups)
    expected = gold.get("expected") if isinstance(gold, dict) else None
    if expected:
        return all(_expected_hit(e, answer) for e in expected)
    return False
