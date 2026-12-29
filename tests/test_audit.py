import pytest
from pathlib import Path
from agentfoundry.audit import detect_framework, audit_path
from agentfoundry._tokenizer import estimate_tokens, _get_encoding
import tempfile, textwrap, os
import sys
from types import SimpleNamespace


def test_detect_langchain():
    src = "from langchain.chat_models import ChatOpenAI\nchat = ChatOpenAI()"
    assert detect_framework(src) == "langchain"


def test_detect_openai_agents():
    src = "from openai import agents\nrunner = agents.Runner.run(agent, input)"
    assert detect_framework(src) == "openai-agents"


def test_detect_unknown():
    assert detect_framework("print('hello')") == "unknown"


@pytest.fixture
def reset_tokenizer():
    _get_encoding.cache_clear()
    yield
    _get_encoding.cache_clear()


def test_estimate_tokens_empty(monkeypatch, reset_tokenizer):
    def get_encoding(name):
        raise AssertionError("empty text should not load the encoding")

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=get_encoding))
    assert estimate_tokens("") == 0


def test_estimate_tokens_basic(monkeypatch, reset_tokenizer):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    # 400 chars -> 100 tokens without tiktoken.
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("a") == 1


def test_estimate_tokens_uses_optional_encoding(monkeypatch, reset_tokenizer):
    calls = []
    inputs = []

    def encode_ordinary(text):
        inputs.append(text)
        return [1, 2, 3]

    def get_encoding(name):
        calls.append(name)
        return SimpleNamespace(encode_ordinary=encode_ordinary)

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=get_encoding))
    for text in ["long input that would previously be estimated by length", "<|endoftext|>"]:
        assert estimate_tokens(text) == 3
    assert calls == ["cl100k_base"]
    assert inputs == ["long input that would previously be estimated by length", "<|endoftext|>"]


def test_estimate_tokens_falls_back_if_encoding_data_unavailable(monkeypatch, reset_tokenizer):
    def get_encoding(name):
        raise OSError("encoding data unavailable")

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=get_encoding))
    assert estimate_tokens("a" * 400) == 100


def test_audit_empty_dir():
    with tempfile.TemporaryDirectory() as d:
        result = audit_path(Path(d))
    assert result.framework == "unknown"
    assert any(f.category == "structure" for f in result.findings)


def test_audit_simple_agent():
    src = textwrap.dedent("""\
        from langchain.chat_models import ChatOpenAI
        SYSTEM_PROMPT = "You are a helpful assistant. " * 300
        messages = self.history  # unbounded
        llm = ChatOpenAI()
    """)
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(src)
        path = Path(f.name)
    try:
        result = audit_path(path)
        assert result.framework == "langchain"
    finally:
        os.unlink(path)


def test_audit_no_cme_flagged():
    src = "from langchain.chat_models import ChatOpenAI\nllm = ChatOpenAI()\n"
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(src)
        path = Path(f.name)
    try:
        result = audit_path(path)
        cme_findings = [fi for fi in result.findings if fi.category == "structure" and "CME" in fi.title]
        assert len(cme_findings) == 1
    finally:
        os.unlink(path)


def test_audit_json_format_keys():
    """Verify audit result has the expected top-level shape."""
    src = "from anthropic import Anthropic\nclient = Anthropic()\n"
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(src)
        path = Path(f.name)
    try:
        result = audit_path(path)
        assert result.framework == "anthropic"
        assert isinstance(result.findings, list)
        assert isinstance(result.stats, dict)
    finally:
        os.unlink(path)
