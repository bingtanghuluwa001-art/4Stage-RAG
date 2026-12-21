"""Streamlit web UI for the 4Stage-RAG baijiu QA system."""

# ═══════════════════════════════════════

# ═══════════════════════════════════════
import os, sys, json, pickle, uuid, re, time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)


env_file = PROJECT_DIR / ".env"
if env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()

# ═══════════════════════════════════════

# ═══════════════════════════════════════
import streamlit as st
import chromadb

from src.utils import Config
from src.embedder import DashScopeEmbedder
from src.indexer import IndexBuilder
from src.graph_store import GraphStore
from src.retriever import HybridRetriever
from src.diagram_generator import select_diagram
from src.constants import COLLECTION_NAME, CHROMA_DIR, GRAPH_FILE, META_FILE
from src.qa_engine import QaEngine
from src.conversation import ConversationManager


st.set_page_config(
    page_title="白酒知识问答",
    page_icon="🍶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════

# ═══════════════════════════════════════
@st.cache_resource
def startup_diagnostics():
    
    status = {"ok": True, "issues": []}

    
    if not os.environ.get("DEEPSEEK_API_KEY"):
        status["ok"] = False
        status["issues"].append("❌ DEEPSEEK_API_KEY 未设置 — 问答功能不可用")
    if not os.environ.get("DASHSCOPE_API_KEY"):
        status["ok"] = False
        status["issues"].append("❌ DASHSCOPE_API_KEY 未设置 — 检索功能不可用")

    
    if not env_file.exists():
        status["issues"].append("⚠️ .env 文件缺失 — 请重建")

    
    chroma_path = PROJECT_DIR / CHROMA_DIR
    if not chroma_path.is_dir() or not list(chroma_path.iterdir()):
        status["issues"].append("⚠️ 向量索引不存在 — 需首次构建")
    else:
        try:
            client = chromadb.PersistentClient(path=str(chroma_path))
            collection = client.get_collection(COLLECTION_NAME)
            status["chunk_count"] = collection.count()
        except Exception:
            status["issues"].append("⚠️ ChromaDB 索引损坏 — 需重建")

    
    graph_path = PROJECT_DIR / "data" / GRAPH_FILE
    if not graph_path.exists():
        status["issues"].append("⚠️ 知识图谱不存在 — 需首次构建")

    
    meta_path = PROJECT_DIR / "data" / META_FILE
    if not meta_path.exists():
        status["issues"].append("⚠️ 页面元数据不存在 — 需首次构建")

    return status

# ═══════════════════════════════════════

# ═══════════════════════════════════════
@st.cache_resource
def load_config():
    return Config.from_yaml(str(PROJECT_DIR / "config.yaml"))

def load_index(_config: Config):
    chroma_path = str(PROJECT_DIR / CHROMA_DIR)
    data_dir = str(PROJECT_DIR / "data")
    graph_path = os.path.join(data_dir, GRAPH_FILE)
    meta_path = os.path.join(data_dir, META_FILE)

    need_rebuild = not (os.path.isdir(chroma_path) and os.listdir(chroma_path)
                        and os.path.exists(graph_path) and os.path.exists(meta_path))

    if need_rebuild:
        with st.spinner("🔨 首次运行，正在构建索引（约1-2分钟）..."):
            try:
                builder = IndexBuilder(_config)
                builder.build(rebuild=True)
            except Exception as e:
                st.error(f"索引构建失败: {e}")
                st.stop()

    try:
        client = chromadb.PersistentClient(path=chroma_path)
        collection = client.get_collection(COLLECTION_NAME)
        _ = collection.count()
        graph = GraphStore.load(graph_path)
        with open(meta_path, "rb") as f:
            page_meta = pickle.load(f)
    except Exception:
        st.warning("⚠️ 索引文件不完整，自动重建中...")
        try:
            builder = IndexBuilder(_config)
            builder.build(rebuild=True)
        except Exception as build_err:
            st.error(f"索引重建失败: {build_err}")
            st.stop()
        client = chromadb.PersistentClient(path=chroma_path)
        collection = client.get_collection(COLLECTION_NAME)
        graph = GraphStore.load(graph_path)
        with open(meta_path, "rb") as f:
            page_meta = pickle.load(f)

    embedder = DashScopeEmbedder(
        model_name=_config.embedding.model,
        dimension=_config.embedding.dimension,
        cache_path=_config.embedding.cache_path if _config.embedding.cache_enabled else "",
    )
    return client, collection, graph, page_meta, embedder

@st.cache_resource
def load_retriever(_config, _collection, _graph, _page_meta, _embedder):
    r = HybridRetriever(_config, _collection, _graph, _page_meta, _embedder)
    r.build_bm25_index()
    r.reranker.warmup()  
    return r

@st.cache_resource
def load_conversation_manager(_config: Config):
    return ConversationManager(_config)

def load_qa_engine(_config: Config):
    return QaEngine(_config)

@st.cache_data
def load_suggested_questions():
    path = PROJECT_DIR / "data" / "suggested_questions.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def render_mermaid_to_image(code: str, label: str = "因果图"):
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://cdn.bootcdn.net/ajax/libs/mermaid/10.9.0/mermaid.min.js"></script>
<script>mermaid.initialize({{startOnLoad:true,theme:'default',securityLevel:'loose'}});</script>
<style>
    body{{margin:0;padding:0;background:#fff;font-family:sans-serif;overflow:hidden}}
    .toolbar{{position:sticky;top:0;z-index:10;background:#f8f9fa;padding:8px 12px;
              border-bottom:1px solid #dee2e6;display:flex;align-items:center;gap:10px}}
    .toolbar input[type=range]{{width:150px}}
    .toolbar button{{padding:4px 12px;cursor:pointer;border:1px solid #ccc;border-radius:4px;background:#fff}}
    .toolbar button:hover{{background:#e9ecef}}
    .toolbar .zoom-label{{min-width:45px;text-align:center;font-size:14px}}
    .viewport{{overflow:auto;height:calc(100vh - 50px)}}
    .diagram{{transform-origin:0 0;padding:10px}}
</style>
</head><body>
<div class="toolbar">
    <button onclick="zoomTo(50)">🔍-</button>
    <input type="range" id="zoomSlider" min="50" max="300" value="100" step="10"
           oninput="zoomTo(this.value)">
    <button onclick="zoomTo(300)">🔍+</button>
    <span class="zoom-label" id="zoomLabel">100%</span>
    <button onclick="resetZoom()" style="margin-left:auto">↺ 重置</button>
</div>
<div class="viewport" id="viewport">
    <div class="diagram" id="diagram">
        <div class="mermaid">{code}</div>
    </div>
</div>
<script>
    function zoomTo(val) {{
        document.getElementById('diagram').style.transform = 'scale(' + (val/100) + ')';
        document.getElementById('zoomSlider').value = val;
        document.getElementById('zoomLabel').textContent = val + '%';
    }}
    function resetZoom() {{ zoomTo(100); }}
</script>
</body></html>"""
    st.components.v1.html(html, height=700, scrolling=False)

def render_answer_with_links(answer: str, page_meta: dict, config: Config) -> str:
    from urllib.parse import quote
    vault_name = Path(config.vault.path).name
    def make_link(match):
        pid = match.group(1)
        if "|" in pid:
            pid = pid.split("|")[0]
        meta = page_meta.get(pid, {})
        title = meta.get("title", pid.split("/")[-1])
        obsidian_uri = f"obsidian://open?vault={quote(vault_name)}&file={quote('10.wiki/' + pid)}"
        return f'<a href="{obsidian_uri}" title="在 Obsidian 中打开: {pid}" style="color:#6c5ce7;text-decoration:none;border-bottom:1px dashed #6c5ce7;">📄 {title}</a>'
    linked = re.sub(r'(?<!\!)\[\[([^\]]+)\]\]', make_link, answer)
    return linked

def render_answer_with_mermaid(answer: str, page_meta: dict, config: Config):
    start_marker = "```mermaid"
    end_marker = "```"
    mermaid_block = None
    before = answer
    after = ""

    start_idx = answer.find(start_marker)
    if start_idx >= 0:
        before = answer[:start_idx]
        content_start = start_idx + len(start_marker)
        while content_start < len(answer) and answer[content_start] in ('\n', '\r'):
            content_start += 1
        end_idx = answer.find(end_marker, content_start)
        if end_idx >= 0:
            mermaid_block = answer[content_start:end_idx].strip()
            after = answer[end_idx + len(end_marker):].lstrip('\n\r')
        else:
            before = answer
    else:
        m = re.search(r'(?:^|\n)(flowchart\s+(?:TB|LR|RL|BT).*?)(?=\n\n[^-\s]|\n## |\n\*\*|\n📋|\n---|\Z)', answer, flags=re.DOTALL)
        if m:
            before = answer[:m.start()]
            mermaid_block = m.group(1).strip()
            after = answer[m.end():]

    if before.strip():
        rendered = render_answer_with_links(before, page_meta, config)
        st.markdown(rendered, unsafe_allow_html=True)

    if mermaid_block:
        with st.container(border=True):
            st.caption("📊 LLM 生成的流程图")
            render_mermaid_to_image(mermaid_block, "LLM图")

    if after.strip():
        rendered = render_answer_with_links(after, page_meta, config)
        st.markdown(rendered, unsafe_allow_html=True)

def get_page_content(page_id: str, page_meta: dict, config: Config) -> str:
    vault_path = Path(config.vault.path)
    md_path = vault_path / "10.wiki" / f"{page_id}.md"
    if md_path.exists():
        return md_path.read_text(encoding="utf-8")
    return page_meta.get(page_id, {}).get("full_text", "（原文暂不可用）")


def _log_query(query: str, retrieval, tokens: dict, latency: float, msg_id: str):
    
    from datetime import datetime
    entry = {
        "timestamp": datetime.now().isoformat(),
        "msg_id": msg_id,
        "query": query[:100],
        "qtype": retrieval.question_type if retrieval else "error",
        "direct_hits": retrieval.direct_count if retrieval else 0,
        "graph_hits": retrieval.graph_count if retrieval else 0,
        "tokens_in": (tokens or {}).get("input", 0),
        "tokens_out": (tokens or {}).get("output", 0),
        "latency_s": round(latency, 2),
        "fallback": retrieval.fallback if retrieval else False,
        "fallback_reason": retrieval.fallback_reason if retrieval else "retrieval_error",
    }
    logs_dir = PROJECT_DIR / "logs"
    logs_dir.mkdir(exist_ok=True)
    with open(logs_dir / "queries.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def _log_feedback(msg_id: str, rating: str, preview: str = ""):
    from datetime import datetime
    entry = {"msg_id": msg_id, "rating": rating, "preview": preview,
             "timestamp": datetime.now().isoformat()}
    logs_dir = PROJECT_DIR / "logs"
    logs_dir.mkdir(exist_ok=True)
    with open(logs_dir / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def _generate_suggestions(retrieval, graph, page_meta):
    suggestions = []
    seen = {h.page_id for h in retrieval.hits}
    for h in retrieval.hits:
        if graph and h.is_direct_hit:
            for nb in list(graph.get_neighbors(h.page_id))[:3]:
                if nb not in seen:
                    title = page_meta.get(nb, {}).get("title", nb.split("/")[-1])
                    if title and len(title) < 25:
                        suggestions.append(f"{title}和这有什么关系？")
                        seen.add(nb)
        if len(suggestions) >= 3:
            break
    types = {h.page_type for h in retrieval.hits}
    if "concept" in types and "source-summary" not in types and len(suggestions) < 3:
        suggestions.append("这些结论的原始论文是什么？")
    return list(dict.fromkeys(suggestions))[:3]

def _should_clarify(query, retrieval_hits, chat_history=None):
    anaphora = ["那个", "这个", "它", "其", "这方面", "那方面", "这点", "这个呢", "那个呢"]
    if any(w in query for w in anaphora) and chat_history and len(chat_history) > 1:
        return True
    if len(query) < 8 and retrieval_hits and len(retrieval_hits) >= 6:
        types = {h.page_type for h in retrieval_hits}
        if len(types) >= 3:
            return True
    return False

def _generate_clarification(retrieval, page_meta: dict) -> str:
    types_hit = list({h.page_type for h in retrieval.hits})
    if len(types_hit) >= 3:
        topics = []
        for h in retrieval.hits[:5]:
            title = page_meta.get(h.page_id, {}).get("title", h.page_id)
            if len(title) < 30:
                topics.append(title)
        if topics:
            return "你的问题涉及多个方向，请选择：\n\n" + "\n".join(f"- {t}" for t in topics[:4]) + "\n\n请指明具体方向，我来详细说明。"
    return "请更具体地描述你的问题，例如具体的工序、参数或异常现象。"

def _render_answer_extras(answer, retrieval, sources, graph, page_meta, config, sid):
    
    
    diagrams = select_diagram(retrieval, graph, page_meta)
    for d in diagrams:
        if d["type"] == "flowchart":
            with st.container(border=True):
                st.caption(f'{d["label"]}（{retrieval.direct_count}张诊断命中）')
                render_mermaid_to_image(d["code"], d["label"])
                
                src_page = d.get("source_page", "")
                diag_cnt = d.get("diag_count", 1)
                if src_page:
                    title = page_meta.get(src_page, {}).get("title", src_page)
                    st.caption(
                        f"📌 数据来源：{title}（`{src_page}`）"
                        + (f" | 共命中 {diag_cnt} 张诊断图谱" if diag_cnt > 1 else "")
                    )

    
    code_suggestions = _generate_suggestions(retrieval, graph, page_meta)
    llm_suggestions = re.findall(r'💡 你可能还想问：\s*\n\s*-\s*(.+?)(?:\n|$)', answer)
    all_suggestions = code_suggestions + llm_suggestions
    if all_suggestions:
        st.markdown("---")
        st.caption("💡 你可能还想问：")
        cols = st.columns(len(all_suggestions[:3]))
        for i, s in enumerate(all_suggestions[:3]):
            if cols[i].button(s, key=f"sug_{sid}_{i}_{s[:10]}"):
                st.session_state.pending_query = s
                st.rerun()

    
    if sources:
        with st.expander("📚 引用来源", expanded=False):
            for src in sources:
                direct_label = "📌 直接命中" if src.get("is_direct_hit") else "🔗 图谱关联"
                st.markdown(
                    f"**#{src.get('index', '?')}** {direct_label} | "
                    f"`{src.get('page_id', '')}` | 相关度: {src.get('relevance', 0):.2f}"
                )
                if src.get("hit_sections"):
                    st.caption(f"章节: {', '.join(src['hit_sections'])}")
                with st.expander(f"📖 查看 {src.get('page_id', '')} 原文"):
                    content = get_page_content(src["page_id"], page_meta, config)
                    if content.startswith("---"):
                        parts = content.split("---", 2)
                        content = parts[2] if len(parts) >= 3 else content
                    st.markdown(content)
                st.divider()

# ═══════════════════════════════════════

# ═══════════════════════════════════════
def _process_query(query, retriever, qa_engine, conversation_mgr, page_meta, config, graph):
    sid = st.session_state.session_id
    msg_id = str(uuid.uuid4())[:8]  
    state = conversation_mgr.get_or_create_session(sid)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        status = st.empty()
        t0 = time.time()

        
        with st.spinner("🔍 检索中..."):
            try:
                retrieval = retriever.retrieve(query)
            except Exception as e:
                st.error(f"检索失败: {e}")
                _log_query(query, None, {}, 0.0, msg_id)
                return

        
        new_hits = [h for h in retrieval.hits if h.page_id not in state.seen_pages]
        if new_hits and len(new_hits) < len(retrieval.hits):
            retrieval.hits = new_hits
            retrieval.direct_count = sum(1 for h in new_hits if h.is_direct_hit)
            retrieval.graph_count = sum(1 for h in new_hits if not h.is_direct_hit)

        status.caption(f"📊 检索: {retrieval.direct_count} 直接 + {retrieval.graph_count} 图谱")

        
        chat_history = conversation_mgr.build_chat_history(sid)
        if _should_clarify(query, retrieval.hits, chat_history):
            clarification = _generate_clarification(retrieval, page_meta)
            st.warning(clarification)
            answer = clarification
            sources = []
            result = {"tokens_used": {}}
        elif config.llm.stream:
            
            status.caption("🤔 生成回答...")
            stream_ph = st.empty()
            answer_text, stream_err = "", None
            try:
                pieces = []
                for piece in qa_engine.answer_stream(query, retrieval, chat_history):
                    pieces.append(piece)
                    status.empty()
                    stream_ph.markdown("".join(pieces) + " ▌")
                answer_text = "".join(pieces)
                stream_ph.empty()
            except Exception as e:
                stream_ph.empty()
                stream_err = e

            if stream_err is not None or len(answer_text.strip()) < 10:
                
                
                
                
                if stream_err is not None:
                    status.caption(f"⏳ 流式异常，回退完整生成路径…（{stream_err}）")
                else:
                    status.caption("⏳ 流式无输出，回退完整生成路径重试…")
                try:
                    result = qa_engine.answer(query, retrieval, chat_history)
                except Exception as e:
                    result = {
                        "answer": f"回答生成异常: {e}",
                        "sources": [],
                        "tokens_used": {},
                        "question_type": retrieval.question_type,
                    }
                status.empty()
            else:
                
                
                
                result = qa_engine.finalize_stream(answer_text, query, retrieval)

            answer = result["answer"]
            sources = result.get("sources", [])

            
            
            
            
            render_answer_with_mermaid(answer, page_meta, config)
            _render_answer_extras(answer, retrieval, sources,
                                  graph, page_meta, config, sid)
        else:
            
            with st.spinner("🤔 生成回答..."):
                try:
                    result = qa_engine.answer(query, retrieval, chat_history)
                except Exception as e:
                    result = {
                        "answer": f"回答生成异常: {e}",
                        "sources": [],
                        "tokens_used": {},
                        "question_type": retrieval.question_type,
                    }

            answer = result["answer"]
            sources = result.get("sources", [])

            render_answer_with_mermaid(answer, page_meta, config)
            _render_answer_extras(answer, retrieval, sources,
                                  graph, page_meta, config, sid)

        
        latency = time.time() - t0

        
        source_ids = [s["page_id"] for s in sources] if sources else []
        _log_query(query, retrieval, result.get("tokens_used", {}), latency, msg_id)
        conversation_mgr.add_turn(sid, query, answer, source_ids)
        if state.topic_depth >= 2:
            conversation_mgr.update_anchor_pages(sid, source_ids)
        else:
            conversation_mgr.detect_deep_dive(sid, source_ids)
            if state.topic_depth < 2:
                conversation_mgr.update_anchor_pages(sid, source_ids)

    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": sources,
        "msg_id": msg_id,
    })

# ═══════════════════════════════════════

# ═══════════════════════════════════════
def main():
    st.title("🍶 白酒知识问答")
    st.caption("基于白酒工艺知识库的智能问答系统")

    
    diag = startup_diagnostics()
    config = load_config()

    if not diag["ok"]:
        for issue in diag["issues"]:
            st.error(issue)
        if not os.environ.get("DEEPSEEK_API_KEY"):
            st.info("💡 请在项目目录下创建 `.env` 文件，内容：\n```\nDEEPSEEK_API_KEY=你的Key\nDASHSCOPE_API_KEY=你的Key\n```")
            st.stop()

    
    with st.spinner("加载知识库..."):
        try:
            client, collection, graph, page_meta, embedder = load_index(config)
        except Exception as e:
            st.error(f"知识库加载失败: {e}")
            st.stop()

    qa_engine = load_qa_engine(config)
    conversation_mgr = load_conversation_manager(config)
    retriever = load_retriever(config, collection, graph, page_meta, embedder)

    
    with st.sidebar:
        st.header("📊 系统状态")

        
        deepseek_ok = bool(os.environ.get("DEEPSEEK_API_KEY"))
        dashscope_ok = bool(os.environ.get("DASHSCOPE_API_KEY"))
        st.caption(f"{'✅' if deepseek_ok else '❌'} DeepSeek | {'✅' if dashscope_ok else '❌'} DashScope")

        c1, c2 = st.columns(2)
        c1.metric("Wiki 页面", len(page_meta))
        try:
            c2.metric("索引 Chunk", collection.count())
        except Exception:
            c2.metric("索引 Chunk", "?")
        try:
            gs = graph.stats()
        except Exception:
            gs = {"nodes": "?", "edges": "?"}
        c3, c4 = st.columns(2)
        c3.metric("图谱节点", gs["nodes"])
        c4.metric("图谱边", gs["edges"])

        st.divider()

        if st.button("🆕 新建会话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.rerun()

        if st.button("🔨 重建索引", use_container_width=True, help="重新解析vault并构建向量索引"):
            with st.spinner("重建中..."):
                st.cache_resource.clear()
                st.cache_data.clear()
                builder = IndexBuilder(config)
                builder.build(rebuild=True)
            st.success("索引已重建，请刷新页面")
            st.rerun()

        st.divider()
        st.subheader("🔥 试试这些问题")
        for item in load_suggested_questions()[:6]:
            if st.button(item["question"], key=f"s_{item['question'][:15]}", use_container_width=True):
                st.session_state.pending_query = item["question"]

        st.divider()
        st.caption(f"LLM: {config.llm.model} | 嵌入: {config.embedding.model}")

    
    defaults = {"messages": [], "session_id": str(uuid.uuid4())[:8],
                "pending_query": None}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    
    if not st.session_state.messages:
        st.info("""
        👋 欢迎！输入白酒工艺问题即可获得带来源标注的回答。

        试试：*「蒸粮结块怎么办」* 或 *「如何降低高级醇」*
        """)

    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_answer_with_mermaid(msg["content"], page_meta, config)
            else:
                st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("msg_id"):
                mid = msg["msg_id"]
                cfb = st.columns([1, 1, 1, 7])
                if cfb[2].button("📋", key=f"copy_{mid}", help="复制回答"):
                    st.toast("已复制！")
                if cfb[0].button("👍", key=f"up_{mid}"):
                    _log_feedback(mid, "up", msg.get("content","")[:50])
                    st.toast("感谢！")
                if cfb[1].button("👎", key=f"down_{mid}"):
                    _log_feedback(mid, "down", msg.get("content","")[:50])
                    st.toast("已记录")

    
    if st.session_state.pending_query:
        q = st.session_state.pending_query
        st.session_state.pending_query = None
        _process_query(q, retriever, qa_engine, conversation_mgr, page_meta, config, graph)

    
    if query := st.chat_input("输入你的白酒问题..."):
        _process_query(query, retriever, qa_engine, conversation_mgr, page_meta, config, graph)

if __name__ == "__main__":
    main()
