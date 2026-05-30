"""Hy-Memory 长期记忆集成。"""
from __future__ import annotations

import logging
from typing import Any

from config import config

_client: Any = None


def get_memory_client() -> Any:
    global _client
    if _client is not None:
        return _client
    try:
        from hy_memory import HyMemoryClient

        mem_cfg = config.memory
        _client = HyMemoryClient.from_config(
            {
                "llm": {
                    "provider": "openai",
                    "model": mem_cfg.get("llm_model", "glm-5.1"),
                    "apiKey": mem_cfg.get("llm_api_key", ""),
                    "baseUrl": mem_cfg.get("llm_base_url", ""),
                },
                "embedder": {
                    "provider": "openai",
                    "model": mem_cfg.get("embedder_model", "BAAI/bge-m3"),
                    "apiKey": mem_cfg.get("embedder_api_key", ""),
                    "baseUrl": mem_cfg.get("embedder_base_url", ""),
                    "dims": mem_cfg.get("embedder_dims", 1024),
                },
                "vector_store": {"provider": "chroma"},
            },
            mode=mem_cfg.get("mode", "pro"),
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("Hy-Memory 初始化失败: %s", exc)
        _client = None
    return _client


def add_memory(content: str, user_id: str = "default", agent_id: str = "bookmate") -> dict:
    client = get_memory_client()
    if client is None:
        return {"success": False, "error": "记忆服务不可用"}
    return client.add(content, user_id=user_id, agent_id=agent_id)


def search_memory(query: str, user_id: str = "default", limit: int = 10) -> list[dict]:
    client = get_memory_client()
    if client is None:
        return []
    result = client.search(query, user_ids=[user_id], agent_ids=["bookmate"], limit=limit)
    return result.get("memories", [])
