"""BookMate API 的 Pydantic 模型。"""
from pydantic import BaseModel


class BookInfo(BaseModel):
    name: str
    path: str
    has_cache: bool
    progress: float
    last_read: str | None = None
    total_chapters: int = 0


class Chapter(BaseModel):
    index: int
    title: str
    level: int
    start_offset: int
    end_offset: int
    chunk_count: int


class ChapterContent(BaseModel):
    chapter: Chapter
    html: str
    chunks: list[dict]


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: str | None = None
    tool_calls: list[dict] | None = None


class ChatRequest(BaseModel):
    message: str
    book_name: str = ""
    quote: str | None = None
    quote_chapter: str | None = None
    chapter_context: str | None = None


class ReadingStats(BaseModel):
    book_name: str
    current_chapter: int
    current_chunk: int
    total_time_seconds: float
    chapter_times: dict[str, float]
    last_read: str


class Highlight(BaseModel):
    id: str
    book_name: str
    chapter_index: int
    text: str
    start_offset: int
    end_offset: int
    color: str
    note: str | None = None
    created_at: str


class ChapterNote(BaseModel):
    book_name: str
    chapter_index: int
    content: str
    updated_at: str
