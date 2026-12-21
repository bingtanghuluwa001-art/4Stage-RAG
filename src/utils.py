"""Utility functions and configuration loading."""

import os
import re
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from src.exceptions import ConfigError, VaultNotFoundError


@dataclass
class VaultConfig:
    path: str = "./vault"


@dataclass
class IndexConfig:
    chunk_min_chars: int = 50
    max_light_page_chars: int = 4000
    strip_sections: list = field(default_factory=lambda: ["被引用", "来源"])
    skip_types: list = field(default_factory=lambda: ["design-doc"])
    skip_dirs: list = field(default_factory=lambda: ["QA系统"])


@dataclass
class EmbeddingConfig:
    model: str = "text-embedding-v3"
    dimension: int = 1024
    cache_enabled: bool = True
    cache_path: str = "data/embedding_cache.pkl"


@dataclass
class RetrievalConfig:
    top_k: int = 10
    multi_query_variants: int = 3
    score_threshold: float = 0.45
    reject_threshold: float = 0.68
    coverage_judge: bool = True   
    rrf_k: int = 60
    rrf_sparse_weight: float = 0.5
    table_bonus: float = 1.05
    type_bias: dict = field(default_factory=lambda: {
        "what": {"concept": 1.05, "overview": 1.03},
        "how": {"concept": 1.03},
        "compare": {"comparison": 1.10, "concept": 1.03},
        "why": {"concept": 1.03},
    })


@dataclass
class GraphConfig:
    max_candidates: int = 20
    max_expanded: int = 8
    neighbor_score_threshold: float = 0.55
    expand_in_links: bool = False  


@dataclass
class RerankConfig:
    strategy: str = "auto"  # "heuristic" | "cross_encoder" | "auto"
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3"
    cross_encoder_candidates: int = 8   
    cross_encoder_max_chars: int = 800  
    recency_weight: float = 0.05        
    recency_decay_days: int = 730       
    direct_hit_bonus: float = 0.10
    table_bonus: float = 0.03
    pagerank_weight: float = 0.05
    type_bonus: dict = field(default_factory=lambda: {
        "concept": 0.05, "comparison": 0.05, "overview": 0.03,
        "entity": 0.00, "source-summary": 0.00,
        "diagnostic": 0.02, "concept-site": 0.03,
    })


@dataclass
class ContextConfig:
    max_tokens: int = 6000
    max_graph_chars: int = 2000


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    model: str = "deepseek-v4-flash"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    temperature: float = 0.3
    max_tokens: int = 2000
    stream: bool = True


@dataclass
class ConversationConfig:
    max_rounds: int = 10
    max_history_tokens: int = 3000
    recent_full_rounds: int = 3


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8501
    log_level: str = "info"


@dataclass
class FallbackConfig:
    bm25_enabled: bool = True
    synonym_map_path: str = "data/synonyms.yaml"


@dataclass
class DataModuleConfig:
    
    enabled: bool = True
    db_path: str = "data/baijiu_prod.db"
    auto_build: bool = True            
    template_enabled: bool = True      
    nl2sql_enabled: bool = True        
    nl2sql_temperature: float = 0.1
    max_rows: int = 20                 
    sources: dict = field(default_factory=lambda: {
        
        "kpi_timeseries": "",
        "anomaly_detail": "",
        "anomaly_std": "",
        "flavor": "",
        
        "std_thresholds": "",
        "std_adjust_rules": "",
        "quality_check": "",
    })


@dataclass
class Config:
    vault: VaultConfig = field(default_factory=VaultConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    data_module: DataModuleConfig = field(default_factory=DataModuleConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        
        if not os.path.exists(path):
            raise ConfigError(f"配置文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        
        raw = os.path.expandvars(raw)

        data = yaml.safe_load(raw)
        if not data:
            raise ConfigError("配置文件为空")

        config = cls()

        if "vault" in data:
            config.vault = VaultConfig(**data["vault"])
        if "index" in data:
            config.index = IndexConfig(**data["index"])
        if "embedding" in data:
            config.embedding = EmbeddingConfig(**data["embedding"])
        if "retrieval" in data:
            config.retrieval = RetrievalConfig(**data["retrieval"])
        if "graph" in data:
            config.graph = GraphConfig(**data["graph"])
        if "rerank" in data:
            rc = data["rerank"]
            if "type_bonus" in rc:
                rc = dict(rc)
                rc["type_bonus"] = dict(rc["type_bonus"])
            config.rerank = RerankConfig(**rc)
        if "context" in data:
            config.context = ContextConfig(**data["context"])
        if "llm" in data:
            config.llm = LLMConfig(**data["llm"])
        if "conversation" in data:
            config.conversation = ConversationConfig(**data["conversation"])
        if "server" in data:
            config.server = ServerConfig(**data["server"])
        if "fallback" in data:
            config.fallback = FallbackConfig(**data["fallback"])
        if "data_module" in data:
            config.data_module = DataModuleConfig(**data["data_module"])

        
        vault_path = Path(config.vault.path)
        if not vault_path.exists():
            raise VaultNotFoundError(f"Vault 路径不存在: {config.vault.path}")

        return config


def normalize_wikilink(link: str) -> str:
    
    
    if "|" in link:
        link = link.split("|")[0]

    
    link = link.strip("[]")

    
    link = re.sub(r'\.md$', '', link)

    
    link = re.sub(r'^(10\.wiki|00\.raw)/', '', link)

    return link


def extract_wikilinks(text: str) -> list[str]:
    
    return re.findall(r'\[\[([^\]]+)\]\]', text)


def count_chinese_chars(text: str) -> int:
    
    return len(re.findall(r'[一-鿿]', text))


def estimate_tokens(text: str, chars_per_token: float = 1.5) -> int:
    
    return int(len(text) / chars_per_token)
