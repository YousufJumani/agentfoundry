"""Token estimator with optional tiktoken support."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _get_encoding():
    """Load the optional encoding once; keep audits usable offline."""
    try:
        import tiktoken
    except ImportError:
        return None

    try:
        return tiktoken.get_encoding("cl100k_base")
    except OSError:
        # The first lookup may need to download the encoding data.
        return None


def estimate_tokens(text: str) -> int:
    """Count with cl100k_base when available, otherwise estimate ~4 chars/token."""
    if not text:
        return 0
    encoding = _get_encoding()
    if encoding is not None:
        # Agent source may contain special token spellings as ordinary text.
        return len(encoding.encode_ordinary(text))
    return max(1, len(text) // 4)
