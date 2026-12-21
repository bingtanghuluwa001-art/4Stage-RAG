"""Offline index builder."""

import os
import sys
import pickle
import chromadb
from pathlib import Path
from datetime import datetime

from src.utils import Config
from src.constants import LIGHT_TYPES, HEAVY_TYPES, CHROMA_DIR
from src.vault_parser import VaultParser, ParsedPage
from src.chunker import VaultChunker, ChunkPair
from src.embedder import DashScopeEmbedder
from src.graph_store import GraphStore


_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if _ENV_FILE.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_ENV_FILE)
    except ImportError:
        for _line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _, _val = _line.partition("=")
                os.environ[_key.strip()] = _val.strip()


class IndexBuilder:
    

    def __init__(self, config: Config):
        self.config = config
        self.vault_path = config.vault.path
        self.chroma_path = CHROMA_DIR
        self.data_dir = os.path.join(os.getcwd(), "data")

        self.parser: VaultParser | None = None
        self.chunker: VaultChunker | None = None
        self.embedder: DashScopeEmbedder | None = None
        self.graph: GraphStore | None = None
        self.page_meta: dict = {}

    def build(self, rebuild: bool = False) -> bool:
        
        print("[Indexer] ===== 白酒知识库索引构建 =====")
        print(f"[Indexer] Vault 路径: {self.vault_path}")
        print(f"[Indexer] ChromaDB 路径: {self.chroma_path}")

        
        self.parser = VaultParser(self.vault_path)
        self.chunker = VaultChunker(
            strip_sections=set(self.config.index.strip_sections),
            min_chars=self.config.index.chunk_min_chars,
        )

        
        print("\n[Indexer] 阶段 1/6: 解析 vault...")
        pages = self.parser.parse_all()
        print(f"[Parser]   解析完成: {len(pages)} 个页面")

        
        skip_dirs = set(self.config.index.skip_dirs)
        skip_types = set(self.config.index.skip_types)
        filtered = []
        for p in pages:
            if p.frontmatter.get("type") in skip_types:
                continue
            if any(d in p.page_id for d in skip_dirs):
                continue
            filtered.append(p)

        print(f"[Parser]   过滤后: {len(filtered)} 个页面（跳过了 {len(pages) - len(filtered)} 个）")
        pages = filtered

        
        type_counts = {}
        for p in pages:
            t = p.frontmatter.get("type", "raw")
            type_counts[t] = type_counts.get(t, 0) + 1
        for t, c in sorted(type_counts.items()):
            print(f"[Parser]     {t}: {c}")

        
        print("\n[Indexer] 阶段 2/6: Small-to-Large 切分...")
        all_pairs: list[ChunkPair] = []
        for p in pages:
            pairs = self.chunker.chunk(p)
            all_pairs.extend(pairs)

        print(f"[Chunker]  总 chunk 数: {len(all_pairs)}")
        light_count = sum(1 for pp in all_pairs
                          if pp.metadata["page_type"] in LIGHT_TYPES)
        heavy_count = sum(1 for pp in all_pairs
                          if pp.metadata["page_type"] in HEAVY_TYPES)
        print(f"[Chunker]  轻量页 chunk: {light_count}, 重量页 chunk: {heavy_count}")

        
        print("\n[Indexer] 阶段 3/6: 构建 page_meta...")
        self.page_meta = self.parser.build_page_meta(pages)
        print(f"[Indexer]  page_meta 条目: {len(self.page_meta)}")

        
        print("\n[Indexer] 阶段 4/6: 向量嵌入...")
        self.embedder = DashScopeEmbedder(
            model_name=self.config.embedding.model,
            dimension=self.config.embedding.dimension,
            cache_path=self.config.embedding.cache_path if self.config.embedding.cache_enabled else "",
        )
        print(f"[Embedder] 模型: {self.config.embedding.model}")
        print(f"[Embedder] 维度: {self.embedder.dimension}")

        texts = [p.index_text for p in all_pairs]
        embeddings = self.embedder.encode_batch(texts)
        print(f"[Embedder] 嵌入完成: {len(embeddings)} 个向量")

        
        print("\n[Indexer] 阶段 5/6: 写入 ChromaDB...")
        client = chromadb.PersistentClient(path=self.chroma_path)

        
        collection_name = "baijiu_wiki"
        if rebuild:
            try:
                client.delete_collection(collection_name)
                print(f"[ChromaDB] 已删除旧 collection: {collection_name}")
            except Exception:
                pass

        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.config.embedding.model,
                "indexed_at": datetime.now().isoformat(),
                "vault_path": self.vault_path,
            }
        )

        
        batch_size = 100
        for i in range(0, len(all_pairs), batch_size):
            batch = all_pairs[i:i + batch_size]
            ids = [p.chunk_id for p in batch]
            docs = [p.index_text for p in batch]
            
            metas = []
            for p in batch:
                clean_meta = {}
                for k, v in p.metadata.items():
                    if isinstance(v, list) and len(v) == 0:
                        clean_meta[k] = ""  
                    else:
                        clean_meta[k] = v
                metas.append(clean_meta)
            embs = [e.tolist() for e in embeddings[i:i + batch_size]]

            collection.add(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=embs,
            )

        print(f"[ChromaDB] 写入完成: {collection.count()} 条记录")

        
        print("\n[Indexer] 阶段 6/6: 构建 Wiki-link 图谱...")
        self.graph = GraphStore()
        self.graph.build_from_pages(pages, self.page_meta)

        stats = self.graph.stats()
        print(f"[Graph]   节点: {stats['nodes']}, 边: {stats['edges']}")
        print(f"[Graph]   平均度: {stats['avg_degree']}")
        if stats['isolated_nodes'] > 0:
            isolated = self.graph.get_isolated_nodes()
            print(f"[Graph]   孤立节点: {stats['isolated_nodes']} 个")
            for n in isolated[:5]:
                print(f"[Graph]     - {n}")
            if len(isolated) > 5:
                print(f"[Graph]     ... 及其他 {len(isolated) - 5} 个")

        
        print("\n[Indexer] 保存到磁盘...")
        os.makedirs(self.data_dir, exist_ok=True)

        graph_path = os.path.join(self.data_dir, "link_graph.gml")
        self.graph.save(graph_path)
        print(f"[Indexer] 图谱已保存: {graph_path}")

        meta_path = os.path.join(self.data_dir, "page_meta.pkl")
        with open(meta_path, "wb") as f:
            
            pickle.dump(self.page_meta, f)
        print(f"[Indexer] page_meta 已保存: {meta_path}")

        print(f"\n[Indexer] ===== 构建完成 =====")
        print(f"[Indexer] 页面: {len(pages)}, Chunks: {len(all_pairs)}")
        print(f"[Indexer] 图谱: {stats['nodes']} 节点, {stats['edges']} 边")
        return True


def main():
    
    import argparse

    parser = argparse.ArgumentParser(description="白酒知识库索引构建器")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--rebuild", action="store_true", help="重建索引（删除旧数据）")
    parser.add_argument("--build", action="store_true", help="构建索引（默认行为）")

    args = parser.parse_args()

    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    os.chdir(project_dir)

    config = Config.from_yaml(args.config)
    builder = IndexBuilder(config)
    success = builder.build(rebuild=args.rebuild)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
