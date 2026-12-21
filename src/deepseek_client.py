"""deepseek_client module."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests


class DeepSeekClient:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 10):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY not set. Set it in environment or pass api_key.")
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def search(self, query: str, top_k: int = 5, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Search text using DeepSeek.

        The exact request body depends on DeepSeek API; this implementation posts a JSON
        payload to `/v1/search`. Adjust as necessary after checking DeepSeek docs.
        """
        url = self._url("v1/search")
        payload: Dict[str, Any] = {"query": query, "top_k": top_k}
        if params:
            payload.update(params)
        resp = requests.post(url, json=payload, headers=self.headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def health(self) -> bool:
        
        try:
            url = self._url("models")
            resp = requests.get(url, headers=self.headers, timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
