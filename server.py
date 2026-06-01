"""BookMate FastAPI 服务端。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.background import BackgroundTasks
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


def _get_sessions_dir(book_name: str) -> Path:
    d = _get_book_data_dir(book_name) / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _archive_current_session(book_name: str) -> str | None:
    """Archive current chat_history.json to sessions/ dir. Returns session_id or None."""
    data_dir = _get_book_data_dir(book_name)
    history = _load_json(data_dir / "chat_history.json", [])
    user_msgs = [m for m in history if m.get("role") == "user"]
    if not user_msgs:
        return None
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(len(history))
    sessions_dir = _get_sessions_dir(book_name)
    _save_json(sessions_dir / f"{session_id}.json", history)
    preview = ""
    msg_count = 0
    for m in history:
        if m.get("role") == "user" and not preview:
            preview = (m.get("content") or "")[:80]
        if m.get("role") in ("user", "assistant"):
            msg_count += 1
    meta = _load_json(sessions_dir / "_index.json", [])
    meta.append({"id": session_id, "created_at": datetime.now().isoformat(), "message_count": msg_count, "preview": preview})
    _save_json(sessions_dir / "_index.json", meta)
    return session_id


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


import threading

_chat_tasks: dict[str, dict] = {}
_chat_lock = threading.Lock()


@app.post("/api/books/{book_name}/chat")
async def chat(book_name: str, req: ChatRequest) -> dict:
    _book_dir_or_404(book_name)
    import uuid
    import threading
    task_id = uuid.uuid4().hex[:12]
    _chat_tasks[task_id] = {
        "book": book_name, "status": "pending", "events": [],
        "message": req.message, "quote": req.quote, "quote_chapter": req.quote_chapter,
        "chapter_context": req.chapter_context,
    }
    # Run in a separate thread with its own event loop
    def _thread_run():
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_run_chat(task_id, book_name, req))
        finally:
            loop.close()
    t = threading.Thread(target=_thread_run, daemon=True)
    t.start()
    return {"task_id": task_id}


async def _run_chat(task_id: str, book_name: str, req: ChatRequest) -> None:
    engine = _get_chat_engine(book_name)
    full_response = ""
    try:
        async for chunk in engine.chat_stream(req.message, req.quote, req.quote_chapter, req.chapter_context):
            with _chat_lock:
                _chat_tasks[task_id]["events"].append(chunk)
                if '"type": "content"' in chunk:
                    data = json.loads(chunk.removeprefix("data: ").strip())
                    full_response += data.get("content", "")
                _chat_tasks[task_id]["status"] = "streaming"
        with _chat_lock:
            _chat_tasks[task_id]["status"] = "done"
        _save_json(_get_book_data_dir(book_name) / "chat_history.json", engine.get_history())
        # Save memory in background
        import asyncio as _aio
        saved_response = full_response

        async def _bg_memory():
            try:
                from memory_service import add_memory
                add_memory(f"用户在读《{book_name}》时问：{req.message[:200]}")
                if saved_response:
                    add_memory(f"伴读助手关于《{book_name}》的回答摘要：{saved_response[:300]}")
            except Exception:
                pass
        _aio.create_task(_bg_memory())
    except Exception as exc:
        with _chat_lock:
            _chat_tasks[task_id]["status"] = "error"
            _chat_tasks[task_id]["events"].append(f"data: {json.dumps({'type': 'content', 'content': f'Error: {exc}'}, ensure_ascii=False)}\n\n")


@app.get("/api/books/{book_name}/chat/poll/{task_id}")
def chat_poll(book_name: str, task_id: str, after: int = 0) -> dict:
    with _chat_lock:
        task = _chat_tasks.get(task_id)
        if not task:
            return {"status": "not_found"}
        events = list(task["events"][after:])
        status = task["status"]
        next_idx = after + len(events)
    return {"status": status, "events": events, "next": next_idx}


@app.get("/api/books/{book_name}/chat/context")
def chat_context(book_name: str) -> dict:
    engine = _get_chat_engine(book_name)
    return {"ratio": engine.ctx.context_usage(), "tokens": engine.ctx.total_tokens(), "window": engine.ctx.context_window}


@app.get("/api/books/{book_name}/chat/history")
def chat_history(book_name: str) -> list[dict]:
    return _load_json(_get_book_data_dir(book_name) / "chat_history.json", [])


@app.get("/api/books/{book_name}/chat/sessions")
def list_sessions(book_name: str) -> dict:
    _book_dir_or_404(book_name)
    sessions_dir = _get_sessions_dir(book_name)
    meta = _load_json(sessions_dir / "_index.json", [])
    meta.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    current_history = _load_json(_get_book_data_dir(book_name) / "chat_history.json", [])
    current_msgs = len([m for m in current_history if m.get("role") in ("user", "assistant")])
    return {"sessions": meta, "current_messages": current_msgs}


@app.get("/api/books/{book_name}/chat/sessions/{session_id}")
def load_session(book_name: str, session_id: str) -> dict:
    _book_dir_or_404(book_name)
    _archive_current_session(book_name)
    session_file = _get_sessions_dir(book_name) / f"{session_id}.json"
    if not session_file.exists():
        raise HTTPException(404, "Session not found")
    history = _load_json(session_file, [])
    _save_json(_get_book_data_dir(book_name) / "chat_history.json", history)
    _chat_engines.pop(book_name, None)
    return {"ok": True}


@app.delete("/api/books/{book_name}/chat/sessions/{session_id}")
def delete_session(book_name: str, session_id: str) -> dict:
    _book_dir_or_404(book_name)
    session_file = _get_sessions_dir(book_name) / f"{session_id}.json"
    if session_file.exists():
        session_file.unlink()
    sessions_dir = _get_sessions_dir(book_name)
    meta = _load_json(sessions_dir / "_index.json", [])
    meta = [s for s in meta if s.get("id") != session_id]
    _save_json(sessions_dir / "_index.json", meta)
    return {"ok": True}


@app.delete("/api/books/{book_name}/chat")
def clear_chat(book_name: str) -> dict:
    _archive_current_session(book_name)
    _chat_engines.pop(book_name, None)
    _save_json(_get_book_data_dir(book_name) / "chat_history.json", [])
    return {"ok": True}


@app.delete("/api/books/{book_name}/chat/last")
def rewind_chat(book_name: str) -> dict:
    engine = _get_chat_engine(book_name)
    msgs = engine.ctx.messages
    # Remove last assistant message
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    # Remove last user message (and any tool messages before it)
    while msgs and msgs[-1].get("role") in ("user", "tool"):
        msgs.pop()
    _save_json(_get_book_data_dir(book_name) / "chat_history.json", engine.get_history())
    return {"ok": True}


@app.get("/api/books/{book_name}/memories")
def get_memories(book_name: str) -> dict:
    try:
        from memory_service import search_memory
        results = search_memory(f"reading {book_name}", limit=20)
        return {"memories": results}
    except Exception as exc:
        return {"memories": [], "error": str(exc)}


@app.get("/api/books/{book_name}/stats")
def get_stats(book_name: str) -> dict:
    return _load_json(_get_book_data_dir(book_name) / "reading_stats.json", {})


@app.post("/api/books/{book_name}/stats")
def update_stats(book_name: str, stats: ReadingStats) -> dict:
    _save_json(_get_book_data_dir(book_name) / "reading_stats.json", stats.model_dump())
    return {"ok": True}


@app.get("/api/books/{book_name}/progress")
def get_progress(book_name: str) -> dict:
    stats = _load_json(_get_book_data_dir(book_name) / "reading_stats.json", {})
    return {"chapter": stats.get("current_chapter", 0), "chunk": stats.get("current_chunk", 0)}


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


@app.put("/api/books/{book_name}/highlights/{highlight_id}")
def update_highlight(book_name: str, highlight_id: str, body: dict) -> dict:
    arr = _load_json(_get_book_data_dir(book_name) / "highlights.json", [])
    for x in arr:
        if x.get("id") == highlight_id:
            if "note" in body:
                x["note"] = body["note"]
            _save_json(_get_book_data_dir(book_name) / "highlights.json", arr)
            return {"ok": True}
    raise HTTPException(404, "Highlight not found")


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

    uvicorn.run("server:app", host=config.server.get("host", "0.0.0.0"), port=config.server.get("port", 8787), reload=False)
