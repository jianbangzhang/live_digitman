r"""
Content filter base class and wordlist-based implementation.

Provides bidirectional content filtering (input + output) with
dual-mode matching: exact string match and regex patterns.

Replaces: digital-human-livestream content_filter.py
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plugins import PluginType, register

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Result of applying a content filter to text."""
    blocked: bool = False
    matched_rule: str | None = None     # Description of the matched rule
    modified_text: str | None = None    # Modified text (if action is "replace")
    action: str = "pass"                # "pass" | "block" | "replace"


class BaseContentFilter(ABC):
    """Abstract base for all content filters."""

    filter_id: str = "base"
    filter_direction: str = "both"      # "input" | "output" | "both"

    @abstractmethod
    def check(self, text: str) -> FilterResult:
        """Check if text passes the filter.

        Returns:
            FilterResult with blocked=False and action="pass" if OK,
            or blocked=True with matched_rule if the text should be filtered.
        """
        ...

    @abstractmethod
    def reload(self) -> None:
        """Hot-reload filter rules from disk."""
        ...


@register(PluginType.FILTER, "wordlist")
class WordlistFilter(BaseContentFilter):
    r"""
    Dual-mode content filter using wordlists.

    Modes:
    - Exact match: Check if any banned word appears as a substring
    - Regex match: Check against compiled regex patterns

    File format (one rule per line):
        # This is a comment
        敏感词1                ← exact match (blocks text containing this)
        敏感词2
        regex:刷\d+单         ← regex match (starts with "regex:" prefix)
        regex:加\s*微\s*信

    Supports bidirectional filtering:
    - Input filtering: checks danmaku/chat messages before LLM
    - Output filtering: checks LLM responses before TTS
    """

    filter_id = "wordlist"

    def __init__(
        self,
        wordlist_path: str | Path = "config/filter/input_blacklist.txt",
        direction: str = "both",
        fallback_reply: str = "这个问题我暂时回答不了哦~",
    ):
        super().__init__()
        self._wordlist_path = Path(wordlist_path)
        self.filter_direction = direction
        self.fallback_reply = fallback_reply

        self._exact_words: set[str] = set()
        self._regex_patterns: list[re.Pattern] = []

        self.reload()

    # --- Core check logic --------------------------------------------------

    def check(self, text: str) -> FilterResult:
        """Check text against all filters.

        Returns FilterResult.blocked=True if any rule matches.
        Exact matches are checked first (faster); regex only if no exact match.
        """
        if not text or not text.strip():
            return FilterResult(blocked=False, action="pass")

        # Stage 1: Exact match (O(n) substring search)
        for word in self._exact_words:
            if word in text:
                return FilterResult(
                    blocked=True,
                    matched_rule=f"包含敏感词: {word}",
                    action="block",
                )

        # Stage 2: Regex match
        for pattern in self._regex_patterns:
            if pattern.search(text):
                return FilterResult(
                    blocked=True,
                    matched_rule=f"匹配敏感模式: {pattern.pattern}",
                    action="block",
                )

        return FilterResult(blocked=False, action="pass")

    def filter_output(self, text: str) -> str:
        """
        Filter LLM output. If blocked, returns fallback_reply.
        If safe, returns the original text.
        """
        result = self.check(text)
        if result.blocked:
            logger.info(f"Output blocked: {result.matched_rule}")
            return self.fallback_reply
        return text

    # --- Loading & Hot-reload ---------------------------------------------

    def reload(self) -> None:
        """Reload wordlist from file. Preserves existing rules on failure."""
        if not self._wordlist_path.exists():
            logger.warning(
                f"Wordlist file not found: {self._wordlist_path}. "
                "Filter will be empty (pass-through)."
            )
            self._exact_words.clear()
            self._regex_patterns.clear()
            return

        exact = set()
        regex = []

        try:
            with open(self._wordlist_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()

                    # Skip empty lines and comments
                    if not line or line.startswith("#"):
                        continue

                    # Regex rules: lines starting with "regex:"
                    if line.startswith("regex:"):
                        pattern_str = line[6:].strip()
                        if pattern_str:
                            try:
                                compiled = re.compile(pattern_str)
                                regex.append(compiled)
                            except re.error as e:
                                logger.warning(
                                    f"Invalid regex '{pattern_str}': {e}. Skipping."
                                )
                    else:
                        # Exact match rule
                        exact.add(line)

            # Atomic swap
            self._exact_words = exact
            self._regex_patterns = regex

            logger.info(
                f"Wordlist loaded: {len(exact)} exact words, "
                f"{len(regex)} regex patterns from {self._wordlist_path}"
            )

        except Exception:
            logger.exception(f"Failed to load wordlist: {self._wordlist_path}")
            # Keep existing rules on failure (fail-safe)

    # --- Management --------------------------------------------------------

    def add_exact_word(self, word: str) -> None:
        """Add an exact-match word at runtime (does not persist)."""
        self._exact_words.add(word)

    def add_regex(self, pattern_str: str) -> bool:
        """Add a regex rule at runtime. Returns True if pattern is valid."""
        try:
            compiled = re.compile(pattern_str)
            self._regex_patterns.append(compiled)
            return True
        except re.error:
            return False

    @property
    def stats(self) -> dict[str, Any]:
        """Filter statistics for admin panel."""
        return {
            "filter_id": self.filter_id,
            "direction": self.filter_direction,
            "wordlist_path": str(self._wordlist_path),
            "exact_words_count": len(self._exact_words),
            "regex_patterns_count": len(self._regex_patterns),
            "fallback_reply": self.fallback_reply,
        }
