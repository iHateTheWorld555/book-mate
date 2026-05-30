"""BookMate FastAPI 服务端。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from ai_chat import ChatEngine
from book_parser import ensure_cache
from config import config
from models import BookInfo, ChapterNote, ChatRequest, Highlight, ReadingStats

app = FastAPI(title="BookMate")
_chat_engines: dict[str, ChatEngine] = {}


def _get_book_dirs() -> list[Path]:
    config.books_dir.mkdir(parents=True, exist_ok=True)
    return [d for d in config.books_dir.iterdir() if d.is_dir() and list(d.glob("*.txt"))]


def _book_dir_or_404(book_name: str) -> Path:
    d = config.books_dir / book_name
    if not d.exists():
        raise HTTPException(404, f"书籍 '{book_name}' 不存在")
    return d


def _get_book_data_dir(book_name: str) -> Path:
    d = config.books_dir / book_name / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def _save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_total_chapters(book_name: str) -> int:
    parser = ensure_cache(_book_dir_or_404(book_name), config.book.get("chunk_size", 2000))
    return len(parser.chapters)


def _get_chat_engine(book_name: str) -> ChatEngine:
    if book_name not in _chat_engines:
        engine = ChatEngine(book_name)
        history = _load_json(_get_book_data_dir(book_name) / "chat_history.json", [])
        if history:
            engine.load_history(history)
        _chat_engines[book_name] = engine
    return _chat_engines[book_name]


@app.get("/api/books", response_model=list[BookInfo])
def list_books() -> list[BookInfo]:
    books: list[BookInfo] = []
    for d in _get_book_dirs():
        stats = _load_json(_get_book_data_dir(d.name) / "reading_stats.json", {})
        parser = ensure_cache(d, config.book.get("chunk_size", 2000))
        books.append(
            BookInfo(
                name=d.name,
                path=str(d),
                has_cache=(d / "cache" / "chapters.json").exists(),
                progress=stats.get("progress", 0.0),
                last_read=stats.get("last_read"),
                total_chapters=len(parser.chapters),
            )
        )
    books.sort(key=lambda b: (b.progress <= 0, b.last_read or ""), reverse=True)
    return books


@app.get("/api/books/{book_name}/chapters")
def chapters(book_name: str) -> dict:
    parser = ensure_cache(_book_dir_or_404(book_name), config.book.get("chunk_size", 2000))
    return parser.to_cache()


@app.get("/api/books/{book_name}/chapters/{chapter_index}")
def chapter_content(book_name: str, chapter_index: int) -> dict:
    parser = ensure_cache(_book_dir_or_404(book_name), config.book.get("chunk_size", 2000))
    ch = parser.get_chapter(chapter_index)
    if ch is None:
        raise HTTPException(404, "章节不存在")
    return {
        "chapter": {
            "index": ch.index,
            "title": ch.title,
            "level": ch.level,
            "start_offset": ch.start_offset,
            "end_offset": ch.end_offset,
            "chunk_count": ch.chunk_count,
        },
        "markdown": ch.text,
        "chunks": [{"index": ck.index, "char_offset": ck.char_offset, "length": len(ck.text), "preview": ck.text[:100]} for ck in ch.chunks],
    }


@app.get("/api/books/{book_name}/read")
def read(book_name: str, chapter: int | None = None, chunk: int | None = None, query: str | None = None) -> dict:
    parser = ensure_cache(_book_dir_or_404(book_name), config.book.get("chunk_size", 2000))
    if query:
        return {"results": parser.search(query)}
    if chunk is not None:
        found = parser.get_chunk(chunk)
        if not found:
            raise HTTPException(404, "chunk 不存在")
        ch, ck = found
        return {"chapter_title": ch.title, "chunk_index": ck.index, "content": ck.text}
    if chapter is not None:
        ch = parser.get_chapter(chapter)
        if not ch:
            raise HTTPException(404, "章节不存在")
        return {"chapter_title": ch.title, "content": ch.text}
    raise HTTPException(400, "必须指定 chapter、chunk 或 query")


@app.post("/api/books/{book_name}/chat")
async def chat(book_name: str, req: ChatRequest) -> StreamingResponse:
    _book_dir_or_404(book_name)
    engine = _get_chat_engine(book_name)

    async def event_stream():
        full_response = ""
        async for chunk in engine.chat_stream(req.message, req.quote, req.quote_chapter):
            yield chunk
            if '"type": "content"' in chunk:
                data = json.loads(chunk.removeprefix("data: ").strip())
                full_response += data.get("content", "")
        _save_json(_get_book_data_dir(book_name) / "chat_history.json", engine.get_history())
        try:
            from memory_service import add_memory

            add_memory(f"用户在读《{book_name}》时问：{req.message[:200]}")
            if full_response:
                add_memory(f"伴读助手关于《{book_name}》的回答摘要：{full_response[:300]}")
        except Exception:
            pass

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/books/{book_name}/chat/context")
def chat_context(book_name: str) -> dict:
    engine = _get_chat_engine(book_name)
    return {"ratio": engine.ctx.context_usage(), "tokens": engine.ctx.total_tokens(), "window": engine.ctx.context_window}


@app.delete("/api/books/{book_name}/chat")
def clear_chat(book_name: str) -> dict:
    _chat_engines.pop(book_name, None)
    _save_json(_get_book_data_dir(book_name) / "chat_history.json", [])
    return {"ok": True}


@app.get("/api/books/{book_name}/stats")
def get_stats(book_name: str) -> dict:
    return _load_json(_get_book_data_dir(book_name) / "reading_stats.json", {})


@app.post("/api/books/{book_name}/stats")
def update_stats(book_name: str, stats: ReadingStats) -> dict:
    _save_json(_get_book_data_dir(book_name) / "reading_stats.json", stats.model_dump())
    return {"ok": True}


@app.post("/api/books/{book_name}/progress")
def update_progress(book_name: str, chapter_index: int, chunk_index: int = 0) -> dict:
    now = datetime.now()
    data_dir = _get_book_data_dir(book_name)
    stats = _load_json(data_dir / "reading_stats.json", {})
    stats["current_chapter"] = chapter_index
    stats["current_chunk"] = chunk_index
    stats["last_read"] = now.isoformat()
    stats["progress"] = min(1.0, chapter_index / max(_get_total_chapters(book_name), 1))
    last_time = stats.get("_last_progress_time")
    if last_time:
        elapsed = (now - datetime.fromisoformat(last_time)).total_seconds()
        chapter_times = stats.get("chapter_times", {})
        key = str(chapter_index)
        chapter_times[key] = chapter_times.get(key, 0.0) + elapsed
        stats["chapter_times"] = chapter_times
        stats["total_time_seconds"] = stats.get("total_time_seconds", 0.0) + elapsed
    stats["_last_progress_time"] = now.isoformat()
    _save_json(data_dir / "reading_stats.json", stats)
    return {"ok": True}


@app.get("/api/books/{book_name}/highlights")
def get_highlights(book_name: str) -> list[dict]:
    return _load_json(_get_book_data_dir(book_name) / "highlights.json", [])


@app.post("/api/books/{book_name}/highlights")
def add_highlight(book_name: str, highlight: Highlight) -> dict:
    arr = _load_json(_get_book_data_dir(book_name) / "highlights.json", [])
    arr.append(highlight.model_dump())
    _save_json(_get_book_data_dir(book_name) / "highlights.json", arr)
    return {"ok": True}


@app.delete("/api/books/{book_name}/highlights/{highlight_id}")
def del_highlight(book_name: str, highlight_id: str) -> dict:
    arr = _load_json(_get_book_data_dir(book_name) / "highlights.json", [])
    arr = [x for x in arr if x.get("id") != highlight_id]
    _save_json(_get_book_data_dir(book_name) / "highlights.json", arr)
    return {"ok": True}


@app.get("/api/books/{book_name}/notes/{chapter_index}")
def get_note(book_name: str, chapter_index: int) -> dict:
    notes = _load_json(_get_book_data_dir(book_name) / "chapter_notes.json", {})
    return notes.get(str(chapter_index), {"content": ""})


@app.post("/api/books/{book_name}/notes/{chapter_index}")
def save_note(book_name: str, chapter_index: int, note: ChapterNote) -> dict:
    notes = _load_json(_get_book_data_dir(book_name) / "chapter_notes.json", {})
    notes[str(chapter_index)] = note.model_dump()
    _save_json(_get_book_data_dir(book_name) / "chapter_notes.json", notes)
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host=config.server.get("host", "0.0.0.0"), port=config.server.get("port", 8787), reload=True)
