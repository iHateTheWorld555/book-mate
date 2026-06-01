"""书籍解析器：TXT -> 章节 -> chunk -> Markdown。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    index: int
    text: str
    char_offset: int


@dataclass
class ParsedChapter:
    index: int
    title: str
    level: int
    text: str
    start_offset: int
    end_offset: int
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


class BookParser:
    CHAPTER_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$")
    PREFACE_RE = re.compile(r"^(前言|序言|序|引言|导言|目录|后记|附录)")
    FOOTNOTE_NUM_RE = re.compile(r"\d{1,3}$")
    MAX_STANDALONE_CHAPTER = 30  # 无小数点的独立章节号上限（排除年份、脚注号等）
    MAX_TITLE_LEN = 80  # 章节标题最大长度

    def __init__(self, text: str, chunk_size: int = 2000):
        self.raw_text = text
        self.chunk_size = chunk_size
        self._chapters: list[ParsedChapter] | None = None
        self._markdown: str | None = None

    @classmethod
    def from_file(cls, path: str | Path, chunk_size: int = 2000) -> "BookParser":
        return cls(Path(path).read_text(encoding="utf-8"), chunk_size=chunk_size)

    @property
    def chapters(self) -> list[ParsedChapter]:
        if self._chapters is None:
            self._parse()
        return self._chapters or []

    @property
    def markdown(self) -> str:
        if self._markdown is None:
            self._parse()
        return self._markdown or ""

    @property
    def has_preface(self) -> bool:
        return bool(self.chapters) and self.chapters[0].level == 0

    def _parse(self) -> None:
        lines = self.raw_text.split("\n")
        chapters: list[ParsedChapter] = []
        md_lines: list[str] = []
        chapter_start_line = 0
        chapter_title = ""
        chapter_level = 0
        chapter_lines: list[str] = []
        found_numbered = False

        def flush() -> None:
            nonlocal chapter_lines, chapter_title, chapter_level, chapter_start_line
            if not chapter_title and not chapter_lines:
                return
            text = "\n".join(chapter_lines).strip()
            chapter = ParsedChapter(
                index=len(chapters),
                title=chapter_title or f"章节 {len(chapters) + 1}",
                level=chapter_level,
                text=text,
                start_offset=sum(len(x) + 1 for x in lines[:chapter_start_line]),
                end_offset=sum(len(x) + 1 for x in lines[:chapter_start_line]) + len(text),
            )
            chapter.chunks = self._make_chunks(chapter, base_index=sum(len(c.chunks) for c in chapters))
            chapters.append(chapter)
            chapter_lines = []

        for i, line in enumerate(lines):
            stripped = line.strip()
            m = self.CHAPTER_RE.match(stripped)
            if m and self._is_valid_chapter(m.group(1), m.group(2)):
                found_numbered = True
                flush()
                chapter_start_line = i
                chapter_title = self._truncate_title(self._strip_footnote(stripped))
                chapter_level = m.group(1).count(".") + 1
                md_lines.append(f"{'#' * chapter_level} {chapter_title}")
                continue

            if not found_numbered and stripped == "目录":
                md_lines.append(stripped)
                continue

            if not found_numbered and stripped and self.PREFACE_RE.match(stripped):
                flush()
                chapter_start_line = i
                chapter_title = self._truncate_title(self._strip_footnote(stripped))
                chapter_level = 0
                md_lines.append(f"### {chapter_title}")
                continue

            chapter_lines.append(stripped)
            md_lines.append(stripped)

        flush()
        # 后处理：移除孤立的独立编号章节（脚注号误判）并重新编号
        filtered = self._filter_standalone_false_positives(chapters)
        # 后处理：移除目录条目（与有内容的章节标题重复且自身无内容的章节）
        filtered = self._filter_toc_duplicates(filtered)
        # 重新编号
        chunk_idx = 0
        for i, ch in enumerate(filtered):
            ch.index = i
            for ck in ch.chunks:
                ck.index = chunk_idx
                chunk_idx += 1
        self._chapters = filtered
        self._markdown = "\n\n".join(md_lines)

    @staticmethod
    def _is_valid_chapter(number: str, title: str) -> bool:
        """过滤误报：独立大数字(年份/脚注号)不算章节标题。"""
        if "." not in number:
            try:
                num = int(number)
            except ValueError:
                return False
            if num > BookParser.MAX_STANDALONE_CHAPTER:
                return False
            # 独立章节号：标题须简洁（≤20字），不含句号等断句符号，不以时间词开头
            if len(title) > 20:
                return False
            if any(p in title for p in "。，；：！？、"):
                return False
            if title.startswith(("年", "岁", "世纪", "月", "日", "周")):
                return False
        return True

    @staticmethod
    def _filter_standalone_false_positives(chapters: list[ParsedChapter]) -> list[ParsedChapter]:
        """移除孤立的独立编号章节：真正的章节号应形成连续序列(1,2,3...)，孤立数字是脚注误判。"""
        # 收集所有独立编号章节的编号
        standalone_nums: dict[int, int] = {}  # num -> index in chapters
        for i, ch in enumerate(chapters):
            m = BookParser.CHAPTER_RE.match(ch.title)
            if m and "." not in m.group(1):
                try:
                    standalone_nums[int(m.group(1))] = i
                except ValueError:
                    pass

        if not standalone_nums:
            return chapters

        # 找出有相邻编号的（num-1 或 num+1 也在列表中）
        valid_nums: set[int] = set()
        for num in standalone_nums:
            if (num - 1) in standalone_nums or (num + 1) in standalone_nums:
                valid_nums.add(num)

        # 如果没有形成任何连续对，全部移除（全是孤立误判）
        if not valid_nums:
            remove_indices = set(standalone_nums.values())
            return [ch for i, ch in enumerate(chapters) if i not in remove_indices]

        # 移除不在连续序列中的孤立编号
        remove_indices = set()
        for num, idx in standalone_nums.items():
            if num not in valid_nums:
                remove_indices.add(idx)

        return [ch for i, ch in enumerate(chapters) if i not in remove_indices]

    @staticmethod
    def _filter_toc_duplicates(chapters: list[ParsedChapter]) -> list[ParsedChapter]:
        """移除目录条目：书籍TXT常在文中/文末附有目录，导致同一编号出现两次。
        策略：检测连续的短章节（chunk≤1）序列，如果其编号与后面的章节重复，则该序列为目录。"""
        if not chapters:
            return chapters

        # 找到所有编号章节的编号
        numbered_ranges: list[tuple[int, str]] = []  # (chapter_index, number_string)
        for i, ch in enumerate(chapters):
            m = BookParser.CHAPTER_RE.match(ch.title)
            if m:
                numbered_ranges.append((i, m.group(1)))

        if len(numbered_ranges) < 2:
            return chapters

        # 检测连续的短章节段（目录特征：chunk≤1 的编号章节连续出现）
        # 找到连续短章节段
        short_runs: list[list[int]] = []  # 每个元素是一段连续的短章节索引
        current_run: list[int] = []
        for idx, num in numbered_ranges:
            if chapters[idx].chunk_count <= 1:
                current_run.append(idx)
            else:
                if len(current_run) >= 3:  # 至少3个连续短章节才算目录
                    short_runs.append(current_run)
                current_run = []
        if len(current_run) >= 3:
            short_runs.append(current_run)

        if not short_runs:
            return chapters

        # 对每个短章节段，检查其编号是否与段外的章节重复
        remove_indices: set[int] = set()
        for run in short_runs:
            run_nums = set()
            for idx in run:
                m = BookParser.CHAPTER_RE.match(chapters[idx].title)
                if m:
                    run_nums.add(m.group(1))

            # 检查这些编号是否在段外也出现
            outside_nums = set()
            for idx, num in numbered_ranges:
                if idx not in set(run) and num in run_nums:
                    outside_nums.add(num)

            # 如果段内编号与段外重复≥3个，该段为目录
            if len(outside_nums) >= 3:
                remove_indices.update(run)

        if not remove_indices:
            return chapters
        result = [ch for i, ch in enumerate(chapters) if i not in remove_indices]

        # 最终兜底：对剩余重复编号，移除 chunk 数较少的
        last_nums: dict[str, int] = {}  # number -> best index (most chunks)
        for i, ch in enumerate(result):
            m = BookParser.CHAPTER_RE.match(ch.title)
            if m:
                num = m.group(1)
                if num not in last_nums or ch.chunk_count > result[last_nums[num]].chunk_count:
                    last_nums[num] = i

        final_remove: set[int] = set()
        for i, ch in enumerate(result):
            m = BookParser.CHAPTER_RE.match(ch.title)
            if m:
                num = m.group(1)
                if i != last_nums[num]:
                    final_remove.add(i)

        if not final_remove:
            return result
        return [ch for i, ch in enumerate(result) if i not in final_remove]

    @staticmethod
    def _strip_footnote(title: str) -> str:
        """去除标题末尾的脚注编号（如"前言8"→"前言"，"什么东西是持存的？3"→"什么东西是持存的？"）。"""
        return BookParser.FOOTNOTE_NUM_RE.sub("", title).rstrip()

    @staticmethod
    def _truncate_title(title: str) -> str:
        """截断过长标题：有些TXT中标题与正文混在同一行。
        策略：1.重复片段检测 2.概念结尾标记 3.逗号截断 4.CJK提取 5.句号/冒号处截断 6.MAX_TITLE_LEN兜底"""
        m = BookParser.CHAPTER_RE.match(title)
        if m:
            prefix = m.group(1) + " "
            body = m.group(2)
            # 检测重复片段：如 "斯多噶主义斯多噶主义" → 取 "斯多噶主义"
            for frag_len in range(2, 8):
                if len(body) > frag_len * 2:
                    frag = body[:frag_len]
                    if body[frag_len:frag_len * 2] == frag:
                        return prefix + frag
            # 概念结尾标记：学/主义/论/说 常标志标题词的结尾
            if len(body) > 8:
                for marker in ("主义", "学说",):
                    idx = body.find(marker)
                    if 2 <= idx <= 6:
                        return prefix + body[:idx + len(marker)]
                for marker in ("学", "论", "说", "派", "法", "道", "术",):
                    idx = body.find(marker)
                    if 2 <= idx <= 7:
                        # 单字标记后若紧跟CJK字符则不是概念结尾（如"哲学家"中的"学"）
                        after_pos = idx + len(marker)
                        if after_pos < len(body) and "\u4e00" <= body[after_pos] <= "\u9fff":
                            continue
                        return prefix + body[:idx + len(marker)]
            # 逗号前是短名词短语（≤12字）→ 截断
            for i, ch in enumerate(body):
                if ch in "，" and 2 <= i <= 12:
                    return prefix + body[:i]
            # X.Y编号：正文只取前2-6个CJK字符作为标题
            if "." in m.group(1) and len(body) > 10:
                cjk_end = 0
                for j, ch in enumerate(body):
                    if "\u4e00" <= ch <= "\u9fff":
                        cjk_end = j + 1
                        if cjk_end >= 6:
                            break
                    elif cjk_end >= 2:
                        break
                if 2 <= cjk_end <= 6:
                    return prefix + body[:cjk_end]
        # 在内部的句号/分号/冒号处截断（非编号标题或编号标题的兜底）
        for i, ch in enumerate(title):
            if ch in "。；：" and i > 3 and i < len(title) - 1:
                return title[:i]
        # 兜底：截断过长标题
        if len(title) > BookParser.MAX_TITLE_LEN:
            cut = title[:BookParser.MAX_TITLE_LEN]
            for sep in "，、：—":
                last = cut.rfind(sep)
                if last > 10:
                    return cut[:last]
            return cut
        return title

    def _make_chunks(self, chapter: ParsedChapter, base_index: int = 0) -> list[Chunk]:
        text = chapter.text
        if not text:
            return []
        chunks: list[Chunk] = []
        pos = 0
        idx = base_index
        while pos < len(text):
            end = min(pos + self.chunk_size, len(text))
            if end < len(text):
                cut = text.rfind("\n", pos, end)
                if cut > pos:
                    end = cut
            chunk_text = text[pos:end].strip()
            if chunk_text:
                chunks.append(Chunk(index=idx, text=chunk_text, char_offset=pos))
                idx += 1
            pos = max(end, pos + 1)
        return chunks

    def get_chapter(self, index: int) -> ParsedChapter | None:
        for ch in self.chapters:
            if ch.index == index:
                return ch
        return None

    def get_chunk(self, global_chunk_index: int) -> tuple[ParsedChapter, Chunk] | None:
        for ch in self.chapters:
            for ck in ch.chunks:
                if ck.index == global_chunk_index:
                    return ch, ck
        return None

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        query_lower = query.lower()
        results: list[dict] = []
        for ch in self.chapters:
            text_lower = ch.text.lower()
            if query_lower in text_lower:
                idx = text_lower.find(query_lower)
                start = max(0, idx - 60)
                end = min(len(ch.text), idx + len(query) + 60)
                results.append(
                    {
                        "chapter_index": ch.index,
                        "chapter_title": ch.title,
                        "snippet": ch.text[start:end].replace("\n", " "),
                        "match_offset": idx,
                    }
                )
        return results[:top_k]

    def to_cache(self) -> dict:
        return {
            "chapters": [
                {
                    "index": ch.index,
                    "title": ch.title,
                    "level": ch.level,
                    "start_offset": ch.start_offset,
                    "end_offset": ch.end_offset,
                    "chunk_count": ch.chunk_count,
                    "chunks": [
                        {"index": ck.index, "char_offset": ck.char_offset, "length": len(ck.text)}
                        for ck in ch.chunks
                    ],
                }
                for ch in self.chapters
            ]
        }


def ensure_cache(book_dir: Path, chunk_size: int = 2000) -> BookParser:
    cache_dir = book_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    chapters_json = cache_dir / "chapters.json"
    md_file = cache_dir / f"{book_dir.name}.md"
    txt_files = list(book_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No txt file found in {book_dir}")
    txt_file = txt_files[0]
    parser = BookParser.from_file(txt_file, chunk_size=chunk_size)
    _ = parser.chapters
    chapters_json.write_text(json.dumps(parser.to_cache(), ensure_ascii=False, indent=2), encoding="utf-8")
    md_file.write_text(parser.markdown, encoding="utf-8")
    return parser
