"""通过 free-search 进行网络搜索。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def web_search(query: str, limit: int = 5) -> list[dict]:
    free_search = Path(__file__).parent.parent / "claude-code-free" / "skills" / "free-search" / "free-search"
    bin_path = str(free_search) if free_search.exists() else "free-search"
    try:
        result = subprocess.run(
            [bin_path, query, "--limit", str(limit), "-f", "json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            items = json.loads(result.stdout)
            return [
                {
                    "title": i.get("title", ""),
                    "url": i.get("url", ""),
                    "snippet": i.get("snippet", ""),
                    "source": i.get("source", ""),
                }
                for i in items[:limit]
            ]
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
        pass
    return [{"error": "网络搜索不可用"}]
