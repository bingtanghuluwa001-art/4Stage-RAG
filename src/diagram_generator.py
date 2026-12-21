"""Code-driven generator for five-layer causal analysis diagrams."""

import re



MERMAID_INIT = (
    "%%{init: {'theme': 'base', "
    "'themeVariables': {"
    "'fontSize': '18px', "
    "'fontFamily': 'Microsoft YaHei, PingFang SC, sans-serif'"
    "}, "
    "'flowchart': {"
    "'nodeSpacing': 40, 'rankSpacing': 50, "
    "'curve': 'basis', 'padding': 15"
    "}}}%%"
)


PROCESS_ORDER = ["泡粮", "蒸粮", "糖化", "摊凉", "入池", "发酵", "吊酒"]


CLASSDEF_TEMPLATE = """\
    classDef cause fill:#ffd43b,stroke:#fab005,color:#222,stroke-width:2px
    classDef anomaly fill:#ff6b6b,stroke:#c92a2a,color:#fff,stroke-width:3px
    classDef check fill:#e599f7,stroke:#ae3ec9,color:#fff,stroke-width:2px
    classDef fix fill:#4dabf7,stroke:#1971c2,color:#fff,stroke-width:2px
    classDef compensate fill:#fab005,stroke:#e67700,color:#222,stroke-width:2px
    classDef downstream fill:#ff922b,stroke:#e8590c,color:#fff,stroke-width:2px
    classDef prevent fill:#51cf66,stroke:#2f9e44,color:#fff,stroke-width:2px"""


# ═══════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════

def _safe_mermaid_label(text: str) -> str:
    
    
    text = text.replace('"', "'")
    
    text = text.replace("<br/>", "___BR___")
    text = text.replace("<br>", "___BR___")
    text = text.replace("&", "&amp;")
    text = text.replace("<", "≤")
    text = text.replace(">", "≥")
    
    text = text.replace("___BR___", "<br/>")
    return text


def _truncate(text: str, max_len: int) -> str:
    
    return text


def _extract_edge_mechanism(cause_text: str) -> str:
    
    
    m = re.search(r'[→——](.{1,12}?)(?:[→——]|$)', cause_text)
    if m:
        return m.group(1).strip()[:20]

    
    return _truncate(cause_text.strip(), 30)


def _extract_mechanism_lines(cause_text: str) -> list[str]:
    
    lines = []
    
    parts = re.split(r'[→——]', cause_text)
    for part in parts[1:]:  
        part = part.strip()
        if part and len(part) > 2:
            lines.append(_truncate(part, 100))
            if len(lines) >= 2:
                break
    if not lines:
        lines.append(_truncate(cause_text.strip(), 60))
    return lines


def _get_process_index(process_name: str) -> int:
    
    for i, p in enumerate(PROCESS_ORDER):
        if p in process_name:
            return i
    return 99


def _parse_probability(prob_value) -> int:
    
    if isinstance(prob_value, (int, float)):
        if prob_value <= 1.0:
            return int(prob_value * 100)
        return int(prob_value)
    try:
        f = float(prob_value)
        return int(f * 100) if f <= 1.0 else int(f)
    except (ValueError, TypeError):
        return 0


# ═══════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════

def _prepare_cause_label(cause_item: dict, idx: int, main_process: str = "") -> str:
    
    cause_text = cause_item.get("cause", "")
    prob = _parse_probability(cause_item.get("probability", 0))
    cause_process = cause_item.get("process", "")

    
    numbers = "①②③④⑤"
    num = numbers[idx] if idx < len(numbers) else str(idx + 1)

    
    desc = re.split(r'[→——]', cause_text)[0].strip()
    desc = _truncate(desc, 120)

    
    mech_lines = _extract_mechanism_lines(cause_text)

    
    upstream_tag = ""
    if main_process and cause_process:
        cause_idx = _get_process_index(cause_process)
        main_idx = _get_process_index(main_process)
        if 0 <= cause_idx < main_idx:
            upstream_tag = " [上游]"

    label = f"{num} {desc} {prob}%{upstream_tag}"
    for line in mech_lines:
        label += f"<br/>{line}"

    return _safe_mermaid_label(label)


def _prepare_check_label(checks: list[str]) -> str:
    
    parts = []
    for ch in checks[:3]:  
        text = ch.strip().strip('"').strip()
        text = _truncate(text, 300)
        parts.append(text)
    return _safe_mermaid_label("<br/>".join(parts))


def _prepare_fix_label(fixes: list[str]) -> str:
    
    parts = []
    for f in fixes[:3]:  
        text = f.strip().strip('"').strip()
        
        text = re.sub(r'^(当前批次[：:]|下个批次[：:]|本批次[：:]|摊粮处置[：:])', '', text)
        text = _truncate(text, 250)
        parts.append(text)
    return _safe_mermaid_label("<br/>".join(parts))


def _build_compensation_chain(all_fixes: list[list[str]],
                               process_name: str,
                               causes: list[dict] = None) -> list[dict]:
    
    compensations_from_yaml = []

    
    if causes:
        for t in causes:
            comps = t.get("compensations", [])
            if isinstance(comps, list):
                for c in comps:
                    if isinstance(c, dict):
                        proc = c.get("process", "")
                        action = c.get("action", "")
                        if proc and action:
                            comps_proc_idx = _get_process_index(proc)
                            comps_label = _safe_mermaid_label(
                                f"{proc}补偿<br/>{_truncate(action, 60)}")
                            compensations_from_yaml.append(
                                (comps_proc_idx, comps_label))

    if compensations_from_yaml:
        
        compensations_from_yaml.sort(key=lambda x: x[0])
        seen = set()
        unique = []
        for comps_proc_idx, comps_label in compensations_from_yaml:
            if comps_label not in seen:
                seen.add(comps_label)
                unique.append(comps_label)
        chain = []
        for i, label in enumerate(unique[:4]):
            node_id = chr(ord('A') + i)
            chain.append({"id": f"P{node_id}", "label": label})
        return chain

    
    compensation_items = []  # [(process_idx, label_text)]
    comp_keywords = ["补偿", "弥补"]

    for fix_list in all_fixes:
        for f in fix_list:
            text = f.strip().strip('"').strip()
            has_comp = any(kw in text for kw in comp_keywords)
            if not has_comp:
                continue
            proc_idx = 99
            proc_name = ""
            for p in PROCESS_ORDER:
                if p in text:
                    proc_idx = _get_process_index(p)
                    proc_name = p
                    break
            action = re.sub(r'^.*?补偿[：:]', '', text)
            action = re.sub(r'^[^：:]*[：:]', '', action) if action == text else action
            action = _truncate(action.strip(), 100)
            label = f"{proc_name}补偿<br/>{action}"
            compensation_items.append((proc_idx, _safe_mermaid_label(label)))

    if not compensation_items:
        return []

    compensation_items.sort(key=lambda x: x[0])
    seen = set()
    unique = []
    for proc_idx, label in compensation_items:
        if label not in seen:
            seen.add(label)
            unique.append(label)

    chain = []
    for i, label in enumerate(unique[:4]):
        node_id = chr(ord('A') + i)
        chain.append({"id": f"P{node_id}", "label": label})

    return chain


def _build_downstream_chain(cooc: list[dict]) -> list[dict]:
    
    if not cooc:
        return []

    nodes = []
    for i, c in enumerate(cooc[:4]):
        node_desc = c.get("node", "")[:30]
        
        node_desc = re.sub(r'^\|\s*', '', node_desc).strip()
        node_desc = _truncate(node_desc, 80)
        rate = c.get("rate", "")
        proc = c.get("process", "")
        nodes.append({
            "id": f"D{i + 1}",
            "label": _safe_mermaid_label(node_desc),
            "rate": rate,
            "process": proc,
        })

    return nodes


def _build_prevention(all_fixes: list[list[str]]) -> str | None:
    
    prevention_items = []
    prev_keywords = ["下个批次", "下批", "后续批次", "预防", "严格按", "新粮试产"]

    for fix_list in all_fixes:
        for f in fix_list:
            text = f.strip().strip('"').strip()
            if any(text.startswith(kw) for kw in prev_keywords):
                
                rule = _truncate(text, 250)
                prevention_items.append(rule)

    if not prevention_items:
        return None

    return _safe_mermaid_label("<br/>".join(prevention_items[:4]))


# ═══════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════

def generate_flowchart(retrieval, page_meta: dict, graph=None) -> str:
    
    hit = _top_diag_hit(retrieval)
    if not hit:
        return ""

    pid = hit.page_id
    meta = page_meta.get(pid, {})
    tree = meta.get("diagnostic_tree", [])
    if not tree:
        return ""

    cooc = meta.get("cooccurrence", [])
    anomaly_criteria = meta.get("anomaly_criteria", "")
    process_name = meta.get("process", "")

    
    symptom = _extract_symptom_name(pid, meta)

    lines = []
    lines.append(MERMAID_INIT)
    lines.append("flowchart LR")
    lines.append("")

    
    lines.append("    %% ═══ ① 根因 → 异常 ═══")
    causes = tree[:5]  
    r_nodes = []
    for i, t in enumerate(causes):
        label = _prepare_cause_label(t, i, process_name)
        mechanism = _extract_edge_mechanism(t.get("cause", ""))
        lines.append(f'    R{i + 1}["{label}"]')
        lines.append(f'    R{i + 1} -->|"{mechanism}"| Z(("{symptom}"))')
        r_nodes.append(f"R{i + 1}")
    lines.append("")

    
    lines.append("    %% ═══ ② 排查 ═══")
    c_nodes = []
    checks_seen = set()
    for i, t in enumerate(causes):
        checks = t.get("check", [])
        if not checks:
            continue
        label = _prepare_check_label(checks)
        if label and label not in checks_seen:
            checks_seen.add(label)
            cid = f"C{len(c_nodes) + 1}"
            
            edge_label = _extract_edge_mechanism(t.get("cause", ""))
            check_edge = _truncate(f"查{edge_label}", 15) if edge_label else "检查"
            lines.append(f'    Z -.->|"{check_edge}"| {cid}["{label}"]')
            c_nodes.append(cid)
    lines.append("")

    
    lines.append("    %% ═══ ③ 处置 ═══")
    f_nodes = []
    fixes_seen = set()
    all_fixes = []
    for i, t in enumerate(causes):
        fixes = t.get("fix", [])
        all_fixes.append(fixes)
        label = _prepare_fix_label(fixes)
        if label and label not in fixes_seen:
            fixes_seen.add(label)
            fid = f"F{len(f_nodes) + 1}"
            
            c_ref = f"C{min(i + 1, len(c_nodes))}" if c_nodes else None
            if c_ref and c_ref in c_nodes:
                lines.append(f'    {c_ref} -->|"确认"| {fid}["{label}"]')
            else:
                lines.append(f'    {fid}["{label}"]')
            f_nodes.append(fid)

    
    comp_chain = _build_compensation_chain(all_fixes, process_name, causes)
    if comp_chain and len(f_nodes) >= 2:
        lines.append("")
        lines.append("    %% ── 逐级补偿链 ──")
        
        f_join = " & ".join(f_nodes[:4])
        pa_id = comp_chain[0]["id"]
        lines.append(f'    {f_join} --> {pa_id}["{comp_chain[0]["label"]}"]')
        for j in range(1, len(comp_chain)):
            prev_id = comp_chain[j - 1]["id"]
            cur_id = comp_chain[j]["id"]
            lines.append(f'    {prev_id} --> {cur_id}["{comp_chain[j]["label"]}"]')
    elif f_nodes:
        
        if len(f_nodes) >= 2:
            f_join = " & ".join(f_nodes[:4])
            lines.append(f'    {f_join} --> PA["逐级补偿下游工序"]')
            comp_chain = [{"id": "PA", "label": "逐级补偿下游工序"}]
        else:
            comp_chain = []
    lines.append("")

    
    lines.append("    %% ═══ ④ 下游传导 ═══")
    downstream_nodes = _build_downstream_chain(cooc)
    if downstream_nodes:
        d_nodes = []
        for dn in downstream_nodes:
            rate_label = dn["rate"] if dn["rate"] else ""
            edge_label = f'共现{rate_label}' if rate_label else "传导"
            lines.append(f'    Z -->|"{edge_label}"| {dn["id"]}["{dn["label"]}"]')
            d_nodes.append(dn)

        
        d_nodes_sorted = sorted(d_nodes, key=lambda d: _get_process_index(d["process"]))
        for j in range(1, len(d_nodes_sorted)):
            prev_d = d_nodes_sorted[j - 1]
            cur_d = d_nodes_sorted[j]
            prev_idx = _get_process_index(prev_d["process"])
            cur_idx = _get_process_index(cur_d["process"])
            
            if 1 <= cur_idx - prev_idx <= 2:
                lines.append(f'    {prev_d["id"]} --> {cur_d["id"]}')
        lines.append("")

    
    prevention_label = _build_prevention(all_fixes)
    if prevention_label and f_nodes:
        lines.append("    %% ═══ ⑤ 预防 ═══")
        f_join_prevent = " & ".join(f_nodes[:4])
        lines.append(f'    {f_join_prevent} ==>|"强制执行"| N["{prevention_label}"]')
        lines.append("")

    # ═══════════════════ classDef ═══════════════════
    lines.append(CLASSDEF_TEMPLATE)
    lines.append("")

    
    if r_nodes:
        lines.append(f"    class {','.join(r_nodes)} cause")
    lines.append("    class Z anomaly")
    if c_nodes:
        lines.append(f"    class {','.join(c_nodes)} check")
    if f_nodes:
        lines.append(f"    class {','.join(f_nodes)} fix")
    if comp_chain:
        comp_ids = [c["id"] for c in comp_chain]
        lines.append(f"    class {','.join(comp_ids)} compensate")
    if downstream_nodes:
        d_ids = [dn["id"] for dn in downstream_nodes]
        lines.append(f"    class {','.join(d_ids)} downstream")
    if prevention_label and f_nodes:
        lines.append("    class N prevent")

    return "\n".join(lines) if len(lines) > 5 else ""


def _extract_symptom_name(page_id: str, meta: dict) -> str:
    
    
    title = meta.get("title", "")
    if title:
        
        title = re.sub(r'根因图谱$', '', title).strip()
        if len(title) <= 15:
            return _safe_mermaid_label(title)

    
    name = page_id.split("/")[-1]
    name = re.sub(r'^\d+-', '', name)
    name = re.sub(r'-?异常根因图谱$', '', name)
    
    parts = name.split("-")
    if len(parts) >= 2:
        name = "-".join(parts[1:])
    return _safe_mermaid_label(_truncate(name, 20))


def _top_diag_hit(retrieval):
    
    for h in retrieval.hits:
        if h.page_type == "diagnostic" and h.is_direct_hit:
            return h
    
    for h in retrieval.hits:
        if h.page_type == "diagnostic":
            return h
    return None


def select_diagram(retrieval, graph, page_meta: dict) -> list:
    
    diag_hits = [h for h in retrieval.hits if h.page_type == "diagnostic"]
    if not diag_hits:
        return []
    flow = generate_flowchart(retrieval, page_meta, graph)
    if flow:
        
        main_hit = None
        for h in diag_hits:
            if h.is_direct_hit:
                main_hit = h
                break
        if not main_hit:
            main_hit = diag_hits[0]
        return [{
            "type": "flowchart",
            "label": "📊 因果分析图",
            "code": flow,
            "source_page": main_hit.page_id,
            "diag_count": len(diag_hits),
        }]
    return []
