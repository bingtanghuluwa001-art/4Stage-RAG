"""DashScope text embedding wrapper."""

import hashlib
import os
import pickle
import time
import numpy as np
from openai import OpenAI


class DashScopeEmbedder:
    

    def __init__(self, model_name: str = "text-embedding-v3",
                 api_key: str = "", dimension: int = 1024,
                 normalize: bool = True, cache_path: str = "",
                 cache_size: int = 2000):
        self.model_name = model_name
        self.dimension_val = dimension
        self.normalize = normalize

        self._cache: dict[str, np.ndarray] = {}
        self._cache_path = cache_path
        self._cache_size = cache_size
        self._last_save = 0.0
        if cache_path and os.path.exists(cache_path):
            
            
            
            for _attempt in range(2):
                try:
                    with open(cache_path, "rb") as f:
                        self._cache = pickle.load(f)
                    break
                except Exception as e:
                    if _attempt == 0:
                        print(f"[Embedder] 缓存读取失败，重试: {e}", flush=True)
                        time.sleep(1)
                    else:
                        print(f"[Embedder] 缓存读取失败（已重试），置空重新编码: {e}",
                              flush=True)
                        self._cache = {}

        key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        if not key:
            raise ValueError(
                "未设置 DASHSCOPE_API_KEY 环境变量。"
                "请在终端中运行: set DASHSCOPE_API_KEY=your-key"
            )

        self.client = OpenAI(
            api_key=key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    @property
    def dimension(self) -> int:
        
        return self.dimension_val

    def _cache_key(self, text: str, text_type: str) -> str:
        
        return hashlib.sha256(f"{text_type}:{text}".encode("utf-8")).hexdigest()

    def _cache_get(self, text: str, text_type: str):
        return self._cache.get(self._cache_key(text, text_type))

    def _cache_put(self, text: str, text_type: str, vec: np.ndarray):
        key = self._cache_key(text, text_type)
        if len(self._cache) >= self._cache_size and key not in self._cache:
            
            for k in list(self._cache.keys())[:self._cache_size // 2]:
                del self._cache[k]
        self._cache[key] = vec
        
        if self._cache_path and time.time() - self._last_save > 60:
            self.flush_cache()

    def flush_cache(self):
        
        if not self._cache_path:
            return
        try:
            import tempfile
            tmp_path = self._cache_path + ".tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(self._cache, f)
            os.replace(tmp_path, self._cache_path)
            self._last_save = time.time()
        except Exception:
            try:
                if os.path.exists(self._cache_path + ".tmp"):
                    os.remove(self._cache_path + ".tmp")
            except OSError:
                pass

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def encode(self, text: str) -> np.ndarray:
        
        cached = self._cache_get(text, "query")
        if cached is not None:
            return cached
        result = self._call_api([text], text_type="query")
        vec = np.array(result[0], dtype=np.float32)
        self._cache_put(text, "query", vec)
        return vec

    def encode_batch(self, texts: list[str], batch_size: int = 6) -> list[np.ndarray]:
        
        out: list[np.ndarray] = []
        missed_idx: list[int] = []
        for i, t in enumerate(texts):
            cached = self._cache_get(t, "document")
            if cached is not None:
                out.append(cached)
            else:
                out.append(None)
                missed_idx.append(i)

        max_retries = 3
        for start in range(0, len(missed_idx), batch_size):
            idx_slice = missed_idx[start:start + batch_size]
            batch = [texts[i] for i in idx_slice]

            for attempt in range(max_retries):
                try:
                    embs = self._call_api(batch, text_type="document")
                    break
                except Exception as e:
                    
                    if hasattr(e, 'status_code') and 400 <= e.status_code < 500 and e.status_code != 429:
                        raise
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt
                        print(f"[Embedder] 重试 {attempt + 1}/{max_retries}（{wait}s 后）: {e}")
                        time.sleep(wait)
                    else:
                        raise

            for i, emb in zip(idx_slice, embs):
                vec = np.array(emb, dtype=np.float32)
                out[i] = vec
                self._cache_put(texts[i], "document", vec)

            if start + batch_size < len(missed_idx):
                print(f"[Embedder] 进度: {min(start + batch_size, len(missed_idx))}/{len(missed_idx)}")
                time.sleep(0.5)

        return out

    def _call_api(self, texts: list[str], text_type: str = "document") -> list[list[float]]:
        
        resp = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
            dimensions=self.dimension_val,
            extra_body={"text_type": text_type},
        )
        return [d.embedding for d in resp.data]

    def is_loaded(self) -> bool:
        return True  
