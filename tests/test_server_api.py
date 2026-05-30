"""BookMate 服务端 API 集成测试。"""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# 在 import server 之前，先准备测试用的书籍目录
BOOK_MATE_ROOT = Path(__file__).parent.parent
TEST_BOOK_DIR = BOOK_MATE_ROOT / "books" / "测试书"
TEST_BOOK_DIR.mkdir(parents=True, exist_ok=True)

# 创建测试用 TXT 文件
TEST_TXT = TEST_BOOK_DIR / "测试书.txt"
if not TEST_TXT.exists():
    TEST_TXT.write_text(
        "前言\n这是前言内容。\n\n目录\n\n1 第一章\n\n第一章的内容在这里。\n还有更多内容。\n\n1.1 第一节\n\n第一节的内容。\n\n2 第二章\n\n第二章内容。\n",
        encoding="utf-8",
    )

from server import app


@pytest.fixture
def client():
    return TestClient(app)


# ---- 书架 API ----

class TestBookList:
    def test_获取书籍列表(self, client):
        r = client.get("/api/books")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        # 至少有测试书和西方哲学史
        names = [b["name"] for b in data]
        assert "测试书" in names

    def test_书籍信息字段(self, client):
        r = client.get("/api/books")
        books = r.json()
        book = next(b for b in books if b["name"] == "测试书")
        assert "name" in book
        assert "path" in book
        assert "has_cache" in book
        assert "progress" in book
        assert "total_chapters" in book


class TestChapters:
    def test_获取章节列表(self, client):
        r = client.get("/api/books/测试书/chapters")
        assert r.status_code == 200
        data = r.json()
        assert "chapters" in data
        chapters = data["chapters"]
        assert len(chapters) >= 3  # 前言 + 第一章 + 第一节 + 第二章

    def test_章节字段(self, client):
        r = client.get("/api/books/测试书/chapters")
        chapters = r.json()["chapters"]
        ch = chapters[0]
        assert "index" in ch
        assert "title" in ch
        assert "level" in ch
        assert "chunk_count" in ch

    def test_不存在的书404(self, client):
        r = client.get("/api/books/不存在的书/chapters")
        assert r.status_code == 404


class TestChapterContent:
    def test_获取章节内容(self, client):
        r = client.get("/api/books/测试书/chapters/0")
        assert r.status_code == 200
        data = r.json()
        assert "markdown" in data
        assert "chapter" in data
        assert "chunks" in data

    def test_章节markdown非空(self, client):
        r = client.get("/api/books/测试书/chapters/0")
        data = r.json()
        assert len(data["markdown"]) > 0

    def test_不存在的章节404(self, client):
        r = client.get("/api/books/测试书/chapters/999")
        assert r.status_code == 404


class TestReadAPI:
    def test_按章节读取(self, client):
        r = client.get("/api/books/测试书/read", params={"chapter": 0})
        assert r.status_code == 200
        data = r.json()
        assert "content" in data
        assert "chapter_title" in data

    def test_按关键词搜索(self, client):
        r = client.get("/api/books/测试书/read", params={"query": "前言"})
        assert r.status_code == 200
        data = r.json()
        assert "results" in data
        assert len(data["results"]) > 0

    def test_缺少参数400(self, client):
        r = client.get("/api/books/测试书/read")
        assert r.status_code == 400


# ---- 阅读统计 API ----

class TestStats:
    def test_获取统计(self, client):
        r = client.get("/api/books/测试书/stats")
        assert r.status_code == 200

    def test_更新进度(self, client):
        r = client.post("/api/books/测试书/progress", params={"chapter_index": 1, "chunk_index": 0})
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True

        # 验证进度已更新
        stats = client.get("/api/books/测试书/stats").json()
        assert stats.get("current_chapter") == 1


# ---- 高亮 API ----

class TestHighlights:
    def test_添加高亮(self, client):
        highlight = {
            "id": "test-hl-1",
            "book_name": "测试书",
            "chapter_index": 0,
            "text": "这是前言内容",
            "start_offset": 0,
            "end_offset": 6,
            "color": "#ebc9b7",
            "note": "测试批注",
            "created_at": "2026-01-01T00:00:00",
        }
        r = client.post("/api/books/测试书/highlights", json=highlight)
        assert r.status_code == 200

        # 验证获取
        r2 = client.get("/api/books/测试书/highlights")
        assert r2.status_code == 200
        highlights = r2.json()
        assert any(h["id"] == "test-hl-1" for h in highlights)

    def test_删除高亮(self, client):
        # 先添加
        highlight = {
            "id": "test-hl-del",
            "book_name": "测试书",
            "chapter_index": 0,
            "text": "要删除的文本",
            "start_offset": 0,
            "end_offset": 5,
            "color": "#ff0000",
            "created_at": "2026-01-01T00:00:00",
        }
        client.post("/api/books/测试书/highlights", json=highlight)
        # 再删除
        r = client.delete("/api/books/测试书/highlights/test-hl-del")
        assert r.status_code == 200
        # 验证已删除
        highlights = client.get("/api/books/测试书/highlights").json()
        assert not any(h["id"] == "test-hl-del" for h in highlights)


# ---- 笔记 API ----

class TestNotes:
    def test_保存和读取笔记(self, client):
        note = {
            "book_name": "测试书",
            "chapter_index": 0,
            "content": "这是章节笔记",
            "updated_at": "2026-01-01T00:00:00",
        }
        r = client.post("/api/books/测试书/notes/0", json=note)
        assert r.status_code == 200

        r2 = client.get("/api/books/测试书/notes/0")
        assert r2.status_code == 200
        assert r2.json().get("content") == "这是章节笔记"

    def test_未写笔记返回空(self, client):
        r = client.get("/api/books/测试书/notes/99")
        assert r.status_code == 200
        assert r.json().get("content", "") == ""


# ---- 聊天 API ----

class TestChat:
    def test_清空聊天记录(self, client):
        r = client.delete("/api/books/测试书/chat")
        assert r.status_code == 200

    def test_上下文使用率(self, client):
        r = client.get("/api/books/测试书/chat/context")
        assert r.status_code == 200
        data = r.json()
        assert "ratio" in data
        assert "tokens" in data
        assert "window" in data
        assert 0.0 <= data["ratio"] <= 1.0


# ---- 前端页面 ----

class TestFrontend:
    def test_首页返回HTML(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "BookMate" in r.text
        assert "marked" in r.text  # 包含 marked.js 引用
