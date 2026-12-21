"""Multi-turn conversation manager."""

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from src.utils import Config, estimate_tokens


@dataclass
class ConversationState:
    
    session_id: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    history: list = field(default_factory=list)          # [{"role": "user", "content": ...}, ...]
    seen_pages: set = field(default_factory=set)         
    anchor_pages: list = field(default_factory=list)      
    active_topic: str = ""                                
    topic_depth: int = 0                                  
    last_query: str = ""                                  
    last_answer: str = ""                                 


class ConversationManager:
    

    def __init__(self, config: Config):
        self.config = config
        self.sessions: dict[str, ConversationState] = {}
        self.max_rounds = config.conversation.max_rounds
        self.max_history_tokens = config.conversation.max_history_tokens
        self.recent_full_rounds = config.conversation.recent_full_rounds

    def get_or_create_session(self, session_id: str = None) -> ConversationState:
        
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]

        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationState(session_id=session_id)

        return self.sessions[session_id]

    def add_turn(self, session_id: str, query: str, answer: str,
                 source_page_ids: list[str] = None):
        
        state = self.get_or_create_session(session_id)

        state.history.append({"role": "user", "content": query})
        state.history.append({"role": "assistant", "content": answer})

        state.last_query = query
        state.last_answer = answer

        
        if source_page_ids:
            state.seen_pages.update(source_page_ids)

        
        max_messages = self.max_rounds * 2
        if len(state.history) > max_messages:
            state.history = state.history[-max_messages:]

    def build_chat_history(self, session_id: str) -> list[dict]:
        
        state = self.get_or_create_session(session_id)

        if len(state.history) <= self.recent_full_rounds * 2:
            messages = [dict(m) for m in state.history]
        else:
            
            split_idx = len(state.history) - self.recent_full_rounds * 2
            early = state.history[:split_idx]
            recent = [dict(m) for m in state.history[split_idx:]]

            summary = self._summarize_turns(early)
            messages = [{"role": "user", "content": f"[前序对话摘要]\n{summary}"}]
            messages.extend(recent)

        
        while (len(messages) > 2
               and self._total_tokens(messages) > self.max_history_tokens):
            messages.pop(0)

        
        if self._total_tokens(messages) > self.max_history_tokens:
            keep_ratio = self.max_history_tokens / self._total_tokens(messages)
            for m in messages:
                m["content"] = m["content"][:int(len(m["content"]) * keep_ratio)]

        return messages

    def _total_tokens(self, messages: list[dict]) -> int:
        
        return sum(estimate_tokens(m["content"]) for m in messages)

    def get_new_pages(self, session_id: str, page_ids: list[str]) -> list[str]:
        
        state = self.get_or_create_session(session_id)
        return [p for p in page_ids if p not in state.seen_pages]

    def detect_deep_dive(self, session_id: str, current_pages: list[str]) -> bool:
        
        state = self.get_or_create_session(session_id)

        if not state.anchor_pages:
            return False

        anchor_set = set(state.anchor_pages)
        current_set = set(current_pages)
        overlap = len(current_set & anchor_set)

        
        if len(anchor_set) > 0 and overlap / len(anchor_set) >= 0.3:
            state.topic_depth += 1
            return True
        else:
            
            state.topic_depth = 0
            state.anchor_pages = []
            return False

    def update_anchor_pages(self, session_id: str, page_ids: list[str]):
        
        state = self.get_or_create_session(session_id)
        state.anchor_pages = list(set(state.anchor_pages) | set(page_ids[:5]))

    def get_deep_dive_state(self, session_id: str) -> dict:
        
        state = self.get_or_create_session(session_id)
        if state.topic_depth >= 2:
            return {
                "mode": "deep",
                "depth": state.topic_depth,
                "active_topic": state.active_topic or "未命名主题",
                "anchor_count": len(state.anchor_pages),
            }
        return {"mode": "normal", "depth": 0}

    def _summarize_turns(self, turns: list) -> str:
        
        if not turns:
            return ""

        parts = []
        
        queries = [m["content"] for m in turns if m["role"] == "user"]
        parts.append("用户曾问: " + " → ".join(queries[-3:]))

        
        facts = []
        for msg in turns:
            if msg["role"] != "assistant":
                continue
            content = msg["content"]
            
            refs = re.findall(r'\[\[([^\]]+)\]\]', content)
            
            numbers = re.findall(r'\d+\.?\d*\s*(?:℃|%|g/L|kJ|MPa|mm|h|min)', content)
            
            tagged = re.findall(r'[［\[]引用[］\]].*?[。\n]', content)
            if refs:
                facts.append(f"来源: {', '.join(refs[:5])}")
            if numbers:
                facts.append(f"数据: {', '.join(numbers[:5])}")
            if tagged:
                facts.append(f"结论: {tagged[0][:80]}")
            elif len(content) > 20:
                facts.append(f"要点: {content[:120]}")

        
        unique = list(dict.fromkeys(facts))[:10]
        if unique:
            parts.append("关键信息: " + " | ".join(unique))

        return "\n".join(parts)

    def session_count(self) -> int:
        
        return len(self.sessions)
