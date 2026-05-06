"""Prompt complexity classifier for the LLM router."""

from __future__ import annotations

import re


COMPLEX_KEYWORDS = {
    "analyze",
    "architecture",
    "architect",
    "compare",
    "debug",
    "deep",
    "design",
    "evaluate",
    "explain in detail",
    "implement",
    "optimize",
    "plan",
    "reason",
    "refactor",
    "research",
    "strategy",
    "tradeoff",
    "why",
}

SIMPLE_PATTERNS = (
    r"^\s*(hi|hello|hey|yo|namaste|thanks|thank you)\b",
    r"^\s*(what is|who is|when is|where is)\b.{0,80}$",
)


def estimate_tokens(text: str) -> int:
    """Lightweight token estimate that avoids provider-specific tokenizers."""
    if not text.strip():
        return 0
    words = re.findall(r"\S+", text)
    return max(1, int(len(words) * 1.3))


def classify_prompt(prompt: str, token_threshold: int = 80) -> str:
    """Classify a prompt as either ``simple`` or ``complex``.

    The classifier intentionally stays cheap: it combines prompt length, rough
    token count, and obvious reasoning/architecture keywords.
    """
    normalized = prompt.strip().lower()
    if not normalized:
        return "simple"

    token_count = estimate_tokens(normalized)
    if token_count > token_threshold:
        return "complex"

    if any(re.search(pattern, normalized) for pattern in SIMPLE_PATTERNS):
        return "simple"

    if any(keyword in normalized for keyword in COMPLEX_KEYWORDS):
        return "complex"

    if len(normalized) > 350 or normalized.count("?") >= 3:
        return "complex"

    return "simple"
