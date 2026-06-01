"""AI 聊天引擎：工具调用 + SSE 流式 + 上下文压缩。"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from book_parser import ensure_cache
from config import config
from search_service import web_search


class ContextManager:
    def __init__(self, context_window: int, keep_recent: int = 5, keep_recent_turns: int = 20):
        self.context_window = context_window
        self.keep_recent = keep_recent
        self.keep_recent_turns = keep_recent_turns
        self.messages: list[dict[str, Any]] = []

    def estimate_tokens(self, text: str | None) -> int:
        if not text:
            return 0
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return max(1, int(cjk / 1.5 + other / 4))

    def add_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        if self.should_compact():
            self.messages = self.microcompact(self.messages)
            if self.should_compact():
                self.messages = self.summary_compact(self.messages)

    def microcompact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        keep = set(tool_idxs[-self.keep_recent :])
        out: list[dict[str, Any]] = []
        for i, m in enumerate(messages):
            if m.get("role") == "tool" and i not in keep:
                nm = dict(m)
                nm["content"] = "[Old tool result cleared]"
                out.append(nm)
            else:
                out.append(m)
        return out

    def summary_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keep = self.keep_recent_turns * 2
        if len(messages) <= keep:
            return messages
        old = messages[:-keep]
        recent = messages[-keep:]
        pieces = []
        for m in old[-12:]:
            content = (m.get("content") or "").replace("\n", " ")
            pieces.append(f"{m.get('role')}: {content[:120]}")
        summary = {"role": "system", "content": "Compacted summary:\n" + "\n".join(pieces)}
        return [summary] + recent

    def total_tokens(self) -> int:
        return sum(self.estimate_tokens(m.get("content")) for m in self.messages)

    def context_usage(self) -> float:
        return min(1.0, self.total_tokens() / max(self.context_window, 1))

    def should_compact(self) -> bool:
        buffer_size = config.compaction.get("auto_compact_buffer", 33000)
        return self.total_tokens() > max(1, self.context_window - buffer_size)

    def get_messages(self) -> list[dict[str, Any]]:
        return self.messages


class ChatEngine:
    def __init__(self, book_name: str):
        self.book_name = book_name
        self.ctx = ContextManager(
            context_window=config.ai.get("context_window", 202752),
            keep_recent=config.compaction.get("keep_recent_tool_results", 5),
            keep_recent_turns=config.compaction.get("keep_recent_turns", 20),
        )
        self.client = AsyncOpenAI(api_key=config.ai.get("api_key"), base_url=config.ai.get("base_url"))

    def load_history(self, history: list[dict[str, Any]]) -> None:
        self.ctx.messages = history

    def get_history(self) -> list[dict[str, Any]]:
        return self.ctx.get_messages()

    def _build_system_prompt(self) -> str:
        memory_context = ""
        try:
            from memory_service import search_memory

            memories = search_memory(f"reading {self.book_name}")
            if memories:
                facts = [m.get("content", "") for m in memories[:5]]
                memory_context = "\n\n[用户阅读画像与偏好]\n" + "\n".join(f"- {x}" for x in facts)
        except Exception:
            pass
        return (
            f"你是 BookMate 阅读伴读助手。你在陪用户阅读《{self.book_name}》。{memory_context}\n\n"
            "回答关于书籍内容的问题时，应优先调用 read 或 search_book 工具再回答。用中文回答。"
        )

    def _tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "读取章节、分块、或关键字检索",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "chapter": {"type": "integer"},
                            "chunk": {"type": "integer"},
                            "query": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_book",
                    "description": "在书中搜索关键词",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "联网搜索背景信息",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
            },
        ]

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        parser = ensure_cache(config.books_dir / self.book_name, config.book.get("chunk_size", 2000))
        if name == "read":
            if args.get("query"):
                return {"results": parser.search(args["query"])}
            if args.get("chunk") is not None:
                found = parser.get_chunk(args["chunk"])
                if not found:
                    return {"error": "chunk 不存在"}
                ch, ck = found
                return {"chapter": ch.title, "chunk": ck.index, "content": ck.text}
            if args.get("chapter") is not None:
                ch = parser.get_chapter(args["chapter"])
                return {"chapter": ch.title, "content": ch.text} if ch else {"error": "chapter 不存在"}
            return {"error": "missing arguments"}
        if name == "search_book":
            return {"results": parser.search(args.get("query", ""))}
        if name == "web_search":
            return {"results": web_search(args.get("query", ""))}
        return {"error": f"未知工具 {name}"}

    async def chat_stream(self, message: str, quote: str | None = None, quote_chapter: str | None = None, chapter_context: str | None = None) -> AsyncIterator[str]:
        user_content = message
        if chapter_context:
            user_content = f"[当前阅读位置: {chapter_context}]\n\n{message}"
        if quote:
            user_content = f"> [{quote_chapter or '未知章节'}] \"{quote}\"\n\n{user_content}"
        self.ctx.add_message({"role": "user", "content": user_content, "timestamp": datetime.now().isoformat()})

        for round_idx in range(10):
            messages = [{"role": "system", "content": self._build_system_prompt()}] + self.ctx.get_messages()

            # 用流式请求：工具调用需要完整收集，文本响应逐 token 推送
            stream = await self.client.chat.completions.create(
                model=config.ai.get("model"),
                messages=messages,
                tools=self._tools(),
                temperature=config.ai.get("temperature", 0.7),
                max_tokens=config.ai.get("max_output_tokens", 8192),
                stream=True,
            )

            # 收集流式响应
            content_parts: list[str] = []
            tool_calls_map: dict[int, dict[str, Any]] = {}  # index -> {id, name, arguments}
            finish_reason = None

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue

                # 推理内容（如 GLM-5.1 的 reasoning_content）：推送但不计入 content_parts
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    yield "data: " + json.dumps({"type": "thinking", "content": rc}, ensure_ascii=False) + "\n\n"

                # 文本内容：逐 token 推送给前端
                if delta.content:
                    content_parts.append(delta.content)
                    yield "data: " + json.dumps({"type": "content", "content": delta.content}, ensure_ascii=False) + "\n\n"

                # 工具调用：增量收集
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_map:
                            tool_calls_map[idx] = {"id": "", "name": "", "arguments": ""}
                        if tc.id:
                            tool_calls_map[idx]["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                tool_calls_map[idx]["name"] = tc.function.name
                            if tc.function.arguments:
                                tool_calls_map[idx]["arguments"] += tc.function.arguments

                if chunk.choices and chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason

            # 有工具调用：执行工具，继续循环
            if tool_calls_map:
                full_content = "".join(content_parts) or None
                tc_list = [
                    {"id": v["id"], "type": "function", "function": {"name": v["name"], "arguments": v["arguments"]}}
                    for _, v in sorted(tool_calls_map.items())
                ]
                self.ctx.add_message({"role": "assistant", "content": full_content, "tool_calls": tc_list})

                for tc in tc_list:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                    yield "data: " + json.dumps({"type": "tool_status", "tool": tc["function"]["name"]}) + "\n\n"
                    result = self._execute_tool(tc["function"]["name"], args)
                    self.ctx.add_message(
                        {"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": json.dumps(result, ensure_ascii=False)}
                    )

                yield "data: " + json.dumps({"type": "context_usage", "ratio": self.ctx.context_usage()}) + "\n\n"
                continue

            # 纯文本响应：已通过流式推送，记录历史
            full_content = "".join(content_parts)
            self.ctx.add_message({"role": "assistant", "content": full_content, "timestamp": datetime.now().isoformat()})
            yield "data: " + json.dumps({"type": "context_usage", "ratio": self.ctx.context_usage()}) + "\n\n"
            return

        # 达到轮次上限，返回已有内容
        full_content = "".join(content_parts)
        if full_content:
            self.ctx.add_message({"role": "assistant", "content": full_content, "timestamp": datetime.now().isoformat()})
        else:
            full_content = "（工具调用较多，已达到轮次上限。请继续提问，我会基于已获取的信息回答。）"
            self.ctx.add_message({"role": "assistant", "content": full_content, "timestamp": datetime.now().isoformat()})
            yield "data: " + json.dumps({"type": "content", "content": full_content}, ensure_ascii=False) + "\n\n"
