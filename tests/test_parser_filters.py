"""测试 BookParser 误判过滤与脚注清理。"""
from book_parser import BookParser


class TestFootnoteStripping:
    def test_标题末尾脚注数字移除(self):
        assert BookParser._strip_footnote("前言8") == "前言"
        assert BookParser._strip_footnote("什么东西是持存的？3") == "什么东西是持存的？"
        assert BookParser._strip_footnote("1.1 原子论者") == "1.1 原子论者"

    def test_正常标题不变(self):
        assert BookParser._strip_footnote("苏格拉底前的哲学家") == "苏格拉底前的哲学家"
        assert BookParser._strip_footnote("2.1 智者派") == "2.1 智者派"


class TestChapterValidation:
    def test_大数字年份拒绝(self):
        assert BookParser._is_valid_chapter("399", "年，苏格拉底...") is False
        assert BookParser._is_valid_chapter("1755", "年他成为...") is False

    def test_长标题拒绝(self):
        assert BookParser._is_valid_chapter("5", "这是一个非常非常长的标题超过了二十个字符的限制") is False

    def test_含标点标题拒绝(self):
        assert BookParser._is_valid_chapter("3", "标题。有句号") is False
        assert BookParser._is_valid_chapter("3", "标题，有逗号") is False

    def test_时间词开头拒绝(self):
        assert BookParser._is_valid_chapter("19", "世纪的社会重组") is False
        assert BookParser._is_valid_chapter("25", "岁那年") is False

    def test_正常章节号接受(self):
        assert BookParser._is_valid_chapter("1", "苏格拉底前的哲学家") is True
        assert BookParser._is_valid_chapter("2", "苏格拉底") is True

    def test_含小数点编号总是接受(self):
        assert BookParser._is_valid_chapter("1.1", "什么东西是持存的？") is True
        assert BookParser._is_valid_chapter("20.4", "大陆哲学") is True


class TestStandaloneFilter:
    def test_孤立编号全部移除(self):
        """8,17,21 不形成连续序列 → 全部移除。"""
        from book_parser import ParsedChapter, Chunk

        chapters = [
            ParsedChapter(index=0, title="前言", level=0, text="", start_offset=0, end_offset=10),
            ParsedChapter(index=1, title="8 阿那克西米尼", level=1, text="", start_offset=10, end_offset=20),
            ParsedChapter(index=2, title="17 芝诺", level=1, text="", start_offset=20, end_offset=30),
            ParsedChapter(index=3, title="21 阿那克萨戈拉", level=1, text="", start_offset=30, end_offset=40),
            ParsedChapter(index=4, title="1.1 第一节", level=2, text="", start_offset=40, end_offset=50),
        ]
        result = BookParser._filter_standalone_false_positives(chapters)
        assert len(result) == 2
        assert result[0].title == "前言"
        assert result[1].title == "1.1 第一节"

    def test_连续编号保留(self):
        """1,2 形成连续序列 → 保留。"""
        from book_parser import ParsedChapter

        chapters = [
            ParsedChapter(index=0, title="1 苏格拉底前的哲学家", level=1, text="", start_offset=0, end_offset=10),
            ParsedChapter(index=1, title="2 苏格拉底", level=1, text="", start_offset=10, end_offset=20),
            ParsedChapter(index=2, title="1.1 第一节", level=2, text="", start_offset=20, end_offset=30),
        ]
        result = BookParser._filter_standalone_false_positives(chapters)
        assert len(result) == 3

    def test_无独立编号不变(self):
        from book_parser import ParsedChapter

        chapters = [
            ParsedChapter(index=0, title="前言", level=0, text="", start_offset=0, end_offset=10),
            ParsedChapter(index=1, title="1.1 第一节", level=2, text="", start_offset=10, end_offset=20),
        ]
        result = BookParser._filter_standalone_false_positives(chapters)
        assert len(result) == 2


class TestRealBookParsing:
    def test_西方哲学史无伪章节(self):
        parser = BookParser.from_file(
            "/inspire/qb-ilm/project/video-generation/chenxie-25019/hyr/Export-Zhihu-Collections/library/西方哲学史.txt",
            chunk_size=2000,
        )
        for ch in parser.chapters:
            # 独立编号的伪章节（人名+脚注号）应已被移除
            m = BookParser.CHAPTER_RE.match(ch.title)
            if m and "." not in m.group(1):
                assert int(m.group(1)) <= 30, f"误判独立编号章节: {ch.title}"
            # 标题长度应合理（允许少量超出因为有些标题确实较长）
            assert len(ch.title) <= BookParser.MAX_TITLE_LEN + 10, f"标题过长: {ch.title[:80]}..."

    def test_索引连续(self):
        parser = BookParser.from_file(
            "/inspire/qb-ilm/project/video-generation/chenxie-25019/hyr/Export-Zhihu-Collections/library/西方哲学史.txt",
            chunk_size=2000,
        )
        for i, ch in enumerate(parser.chapters):
            assert ch.index == i
        chunk_idx = 0
        for ch in parser.chapters:
            for ck in ch.chunks:
                assert ck.index == chunk_idx
                chunk_idx += 1
