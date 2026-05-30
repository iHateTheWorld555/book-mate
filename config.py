"""BookMate 配置加载器。"""
import os
from pathlib import Path
from typing import Any

import yaml


class Config:
    """从 YAML 加载应用配置，支持环境变量覆盖。"""

    def __init__(self, config_path: str | None = None):
        root = Path(__file__).parent
        path = Path(config_path) if config_path else root / "config.yaml"
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        self._raw = raw
        self.root = root
        self.server = raw.get("server", {})
        self.ai = self._resolve_ai(raw.get("ai", {}))
        self.memory = self._resolve_memory(raw.get("memory", {}))
        self.book = raw.get("book", {})
        self.compaction = raw.get("compaction", {})
        self.books_dir = root / self.book.get("books_dir", "books")

    def _resolve_ai(self, ai: dict[str, Any]) -> dict[str, Any]:
        ai.setdefault("base_url", "https://m9cqke9b8dddcq9mkgdqmjp95emo8ghj.openapi-qb.sii.edu.cn/v1")
        ai.setdefault("api_key", os.getenv("INF_API_KEY", ""))
        ai.setdefault("model", "glm-5.1")
        ai.setdefault("context_window", 202752)
        ai.setdefault("max_output_tokens", 8192)
        ai.setdefault("temperature", 0.7)
        return ai

    def _resolve_memory(self, mem: dict[str, Any]) -> dict[str, Any]:
        mem.setdefault("mode", "pro")
        mem.setdefault("llm_base_url", self.ai["base_url"])
        mem.setdefault("llm_api_key", self.ai["api_key"])
        mem.setdefault("llm_model", self.ai["model"])
        mem.setdefault("embedder_base_url", "https://faro-embedding.openapi-qb-nat.sii.edu.cn/v1")
        mem.setdefault("embedder_api_key", os.getenv("FARO_API_KEY", ""))
        mem.setdefault("embedder_model", "qwen3-embedding-0.6b")
        mem.setdefault("embedder_dims", 1024)
        return mem


config = Config()
