import re
import shutil
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from langchain_core.embeddings import Embeddings
from streamlit.testing.v1 import AppTest

from rag.config import DOCS_DIR, ROOT
from rag.generation import GenerationError, build_user_message, stream_answer
from rag.ingest import clean_text, load_documents, split_documents
from rag.retrieval import build_index, search

SIZE, OVERLAP = 350, 52


class WordEmbeddings(Embeddings):
    """Saco de palavras local: testa o encanamento da busca, não a qualidade da OpenAI."""

    def __init__(self, **_):
        self.vocabulary = {}

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * 4000
        for word in re.findall(r"\w{4,}", text.lower()):
            vector[self.vocabulary.setdefault(word, len(self.vocabulary))] += 1
        return vector


class FakeClaude:
    def __init__(self, texts=(), stop_reason="end_turn", error=None):
        self.texts, self.stop_reason, self.error = texts, stop_reason, error
        self.messages = self

    def stream(self, **kwargs):
        self.request = kwargs
        if self.error:
            raise self.error
        return self

    def __enter__(self):
        self.text_stream = iter(self.texts)
        return self

    def __exit__(self, *_):
        return False

    def get_final_message(self):
        usage = SimpleNamespace(input_tokens=100, output_tokens=20,
                                cache_creation_input_tokens=None, cache_read_input_tokens=5)
        return SimpleNamespace(stop_reason=self.stop_reason, usage=usage)


@pytest.fixture(scope="module")
def pages():
    pages, unreadable = load_documents(DOCS_DIR)
    assert not unreadable
    return pages


@pytest.fixture(scope="module")
def chunks(pages):
    return split_documents(pages, SIZE, OVERLAP)


def test_all_pdfs_are_read(pages):
    assert {p.metadata["fonte"] for p in pages} == {p.name for p in DOCS_DIR.glob("*.pdf")}
    assert all(p.page_content for p in pages)
    assert not any(re.search(r"Página \d+ de \d+", p.page_content) for p in pages)


def test_commission_rates_stay_with_their_product(pages):
    text = "\n".join(p.page_content for p in pages)
    for product, base, accelerator in [
        ("Xperiun Cloud Pro", "12,0%", "15,0%"),
        ("Xperiun Lite", "7,5%", "9,0%"),
        ("Serviços de Setup (One-off)", "4,0%", "5,5%"),
        ("Upsell em Base Ativa", "8,0%", "10,0%"),
    ]:
        line = next(x for x in text.splitlines() if x.startswith(f"Produto / Linha de Serviço: {product}"))
        assert re.findall(r"\d+,\d%", line) == [base, accelerator]


def test_clean_text_keeps_clauses_and_hyphens():
    assert clean_text("1.1. a\nb auxílio-\ncusteio\n1.2. c\nX Página 1 de 2") == "1.1. a b auxílio-custeio\n1.2. c"


def test_chunks_follow_spec(pages, chunks):
    assert all(0 < len(c.page_content) <= SIZE for c in chunks)
    for page in pages:
        mine = [c.page_content for c in chunks if c.metadata["fonte"] == page.metadata["fonte"]
                and c.metadata["pagina"] == page.metadata["pagina"]]
        assert page.page_content.startswith(mine[0]) and page.page_content.endswith(mine[-1])
        for left, right in zip(mine, mine[1:]):
            shared = max(n for n in range(OVERLAP + 1) if left.endswith(right[:n]))
            assert shared >= OVERLAP - 20  # o corte respeita a palavra inteira


def test_search_returns_k_chunks_ranked(chunks):
    hits = search(build_index(chunks, WordEmbeddings()), "vedada a utilização do IGP-M como indexador", 3)
    assert len(hits) == 3
    assert "IGP-M" in hits[0][0].page_content
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True) and all(-0.01 <= s <= 1.01 for s in scores)


def test_generation_sends_prompt_question_and_only_the_chunks(chunks):
    claude = FakeClaude(["Olá", " [1]"])
    assert "".join(stream_answer(claude, "claude-opus-5-5", "Qual o prazo?", chunks[:3])) == "Olá [1]"
    assert claude.request["model"] == "claude-opus-5-5" and claude.request["system"]
    content = claude.request["messages"][0]["content"]
    assert content == build_user_message("Qual o prazo?", chunks[:3])
    assert all(c.page_content in content for c in chunks[:3]) and content.count("<trecho ") == 3


def test_generation_failures_become_readable_errors(chunks):
    request = httpx.Request("POST", "https://api.anthropic.com")
    for claude in [
        FakeClaude(stop_reason="refusal"),
        FakeClaude(["a"], stop_reason="max_tokens"),
        FakeClaude(error=anthropic.APIConnectionError(request=request)),
    ]:
        with pytest.raises(GenerationError):
            list(stream_answer(claude, "m", "p", chunks[:3]))


@pytest.fixture
def app(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("rag.config.load_dotenv", lambda *a, **k: None)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def test_app_without_keys_shows_chunks_and_blocks_search(app, chunks):
    app.run()
    assert not app.exception
    assert app.metric[0].value == str(len(chunks))
    assert app.chat_input[0].disabled


def test_app_search_and_chat(app, monkeypatch):
    claude = FakeClaude(["Cota de R$ 450.000,00", " e R$ 280.000,00 [1]"])
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", WordEmbeddings)
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: claude)
    app.run()
    app.text_input[0].input("cota trimestral sênior")
    app.button[0].click().run()
    assert not app.exception
    assert sum("similaridade" in m.value for m in app.markdown) == 3

    app.chat_input[0].set_value("Qual a cota trimestral?").run()
    assert not app.exception and not app.error
    values = [m.value for m in app.markdown]
    answer = next(i for i, v in enumerate(values) if v.startswith(r"Cota de R\$"))
    assert "similaridade" in values[answer - 1]  # os chunks vêm antes da resposta
    assert any("Resposta 1 · 125 tokens" in c.value for c in app.caption)
    app.chat_input[0].set_value("Qual a cota anual?").run()
    assert not app.exception
    assert any("Resposta 2 · 125 tokens" in c.value for c in app.caption)
    assert len(app.get("vega_lite_chart")) == 1
    assert [turn["tokens"] for turn in app.session_state["history"]] == [
        {"input": 105, "output": 20}
    ] * 2
    app.run()
    assert any(m.value.startswith(r"Cota de R\$") for m in app.markdown)


def test_broken_pdf_does_not_stop_the_others(app, monkeypatch, tmp_path, chunks):
    for path in DOCS_DIR.glob("*.pdf"):
        shutil.copy(path, tmp_path)
    (tmp_path / "quebrado.pdf").write_bytes(b"nao sou um pdf")
    monkeypatch.setattr("rag.config.DOCS_DIR", tmp_path)
    app.run()
    assert not app.exception
    assert any("quebrado.pdf" in w.value for w in app.warning)
    assert app.metric[0].value == str(len(chunks))


def test_only_broken_pdfs_shows_error(app, monkeypatch, tmp_path):
    (tmp_path / "quebrado.pdf").write_bytes(b"nao sou um pdf")
    monkeypatch.setattr("rag.config.DOCS_DIR", tmp_path)
    app.run()
    assert not app.exception
    assert "Nenhum texto" in app.error[0].value


def test_answer_cannot_load_images(app, monkeypatch):
    claude = FakeClaude(["Cota !", "[selo](https://exemplo.invalid/a.png?d=1) \\", "![b](https://exemplo.invalid/b.png)"])
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", WordEmbeddings)
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: claude)
    app.run()
    app.chat_input[0].set_value("Qual a cota?").run()
    app.run()
    answers = [m.value for m in app.markdown if m.value.startswith("Cota ")]
    assert answers and all("!" not in answer for answer in answers)
