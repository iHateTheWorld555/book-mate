from book_parser import BookParser

SAMPLE_TEXT = """前言
这是前言内容。

目录

1 苏格拉底前的哲学家

1.1 什么东西是持存的？

泰勒斯认为万物源于水。
阿那克西曼德认为万物源于无限。

1.2 万物的数学基础

毕达哥拉斯认为万物皆数。

2 苏格拉底

2.1 苏格拉底的生平

苏格拉底生于雅典。
"""


def test_检测编号章节() -> None:
    parser = BookParser(SAMPLE_TEXT)
    chapters = parser.chapters
    assert len(chapters) >= 5
    assert chapters[1].title == "1 苏格拉底前的哲学家"
    assert chapters[2].title == "1.1 什么东西是持存的？"


def test_章节层级() -> None:
    parser = BookParser(SAMPLE_TEXT)
    chapters = parser.chapters
    level_1 = [c for c in chapters if c.level == 1]
    level_2 = [c for c in chapters if c.level == 2]
    assert len(level_1) == 2
    assert len(level_2) == 3


def test_检测前言() -> None:
    parser = BookParser(SAMPLE_TEXT)
    assert parser.chapters[0].title == "前言" or parser.has_preface


def test_chunk大小限制() -> None:
    parser = BookParser(SAMPLE_TEXT, chunk_size=100)
    for chapter in parser.chapters:
        for chunk in chapter.chunks:
            assert len(chunk.text) <= 150


def test_chunk索引连续() -> None:
    parser = BookParser(SAMPLE_TEXT, chunk_size=100)
    global_idx = 0
    for chapter in parser.chapters:
        for chunk in chapter.chunks:
            assert chunk.index == global_idx
            global_idx += 1


def test_标题转为markdown() -> None:
    parser = BookParser(SAMPLE_TEXT)
    md = parser.markdown
    assert "# 1 苏格拉底前的哲学家" in md
    assert "## 1.1 什么东西是持存的？" in md


def test_段落保留() -> None:
    parser = BookParser(SAMPLE_TEXT)
    assert "泰勒斯认为万物源于水。" in parser.markdown
