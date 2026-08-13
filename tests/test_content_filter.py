"""
Tests for the content filter (wordlist-based).
"""

import pytest
import tempfile
from pathlib import Path

from plugins.filter.wordlist_filter import WordlistFilter, FilterResult


class TestWordlistFilter:
    """Test the wordlist content filter."""

    @pytest.fixture
    def wordlist_file(self):
        """Create a temporary wordlist file."""
        content = """# comment
敏感词1
敏感词2
regex:刷\\d+单
regex:加\\s*微信
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write(content)
            path = f.name
        yield path
        Path(path).unlink(missing_ok=True)

    @pytest.fixture
    def filter(self, wordlist_file):
        """Create a WordlistFilter with a temp file."""
        f = WordlistFilter(wordlist_path=wordlist_file)
        return f

    def test_loads_exact_and_regex(self, filter):
        """Both exact words and regex patterns are loaded."""
        assert len(filter._exact_words) == 2
        assert len(filter._regex_patterns) == 2

    def test_exact_match_blocks(self, filter):
        """Exact substring match blocks content."""
        result = filter.check("包含敏感词1的消息")
        assert result.blocked is True
        assert "敏感词1" in result.matched_rule
        assert result.action == "block"

    def test_regex_match_blocks(self, filter):
        """Regex pattern match blocks content."""
        result = filter.check("刷100单")
        assert result.blocked is True
        assert "匹配敏感模式" in result.matched_rule

    def test_safe_text_passes(self, filter):
        """Safe text passes the filter."""
        result = filter.check("今天天气真好")
        assert result.blocked is False
        assert result.action == "pass"

    def test_empty_text_passes(self, filter):
        """Empty text always passes."""
        result = filter.check("")
        assert result.blocked is False
        result = filter.check("   ")
        assert result.blocked is False

    def test_filter_output_replaces(self, filter):
        """Output filtering replaces blocked content with fallback."""
        fallback = filter.fallback_reply  # "这个问题我暂时回答不了哦~"
        result = filter.filter_output("包含敏感词1的回复")
        assert result == fallback

    def test_filter_output_passes_safe(self, filter):
        """Safe output is returned unchanged."""
        text = "今天的直播到此结束，谢谢大家！"
        result = filter.filter_output(text)
        assert result == text

    def test_missing_wordlist_is_empty(self):
        """Missing wordlist file results in empty filter (pass-through)."""
        f = WordlistFilter(wordlist_path="/nonexistent/path.txt")
        result = f.check("anything")
        assert result.blocked is False

    def test_hot_reload(self, filter, wordlist_file):
        """Hot-reload picks up wordlist changes."""
        # Add a new word
        with open(wordlist_file, "a", encoding="utf-8") as f:
            f.write("\n新敏感词\n")

        filter.reload()
        result = filter.check("包含新敏感词")
        assert result.blocked is True

    def test_add_exact_word_runtime(self, filter):
        """Words can be added at runtime."""
        filter.add_exact_word("运行时添加")
        result = filter.check("运行时添加到文本")
        assert result.blocked is True

    def test_add_regex_runtime(self, filter):
        """Regex can be added at runtime."""
        success = filter.add_regex(r"测试\d{3}")
        assert success is True
        result = filter.check("测试123文本")
        assert result.blocked is True

    def test_invalid_regex_rejected(self):
        """Invalid regex patterns are rejected."""
        f = WordlistFilter(wordlist_path="/dev/null")
        assert not f.add_regex("[invalid")

    def test_stats(self, filter):
        """Stats include word counts and path."""
        stats = filter.stats
        assert stats["filter_id"] == "wordlist"
        assert stats["exact_words_count"] > 0
