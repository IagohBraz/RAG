"""Plataforma RAG da Xperiun: uma aba para cada etapa."""

import anthropic
import openai
import streamlit as st
from langchain_openai import OpenAIEmbeddings

from rag.config import DOCS_DIR, load_settings
from rag.generation import SYSTEM_PROMPT, GenerationError, build_user_message, stream_answer
from rag.ingest import load_documents, split_documents
from rag.retrieval import build_index, search

st.set_page_config(page_title="Xperiun RAG", layout="wide")
settings = load_settings()


def docs_fingerprint() -> tuple:
    """Muda quando um PDF é adicionado, removido ou editado, e refaz os chunks e o índice."""
    return tuple(
        (path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in sorted(DOCS_DIR.glob("*.pdf"))
    )


@st.cache_data(show_spinner="Lendo os documentos...", max_entries=1)
def get_pages(fingerprint: tuple):
    return load_documents(DOCS_DIR)


@st.cache_data(max_entries=1)
def get_chunks(fingerprint: tuple, chunk_size: int, chunk_overlap: int):
    return split_documents(get_pages(fingerprint)[0], chunk_size, chunk_overlap)


@st.cache_resource(show_spinner="Gerando embeddings e montando o Chroma...", max_entries=1)
def get_index(fingerprint: tuple, chunk_size: int, chunk_overlap: int, model: str, _api_key: str):
    embeddings = OpenAIEmbeddings(model=model, api_key=_api_key)
    return build_index(get_chunks(fingerprint, chunk_size, chunk_overlap), embeddings)


def run_search(question: str):
    """Busca os K chunks. Devolve None e mostra o motivo se não for possível."""
    try:
        index = get_index(*chunk_key, settings.embedding_model, settings.openai_api_key)
        return search(index, question, settings.top_k)
    except openai.AuthenticationError:
        st.error("A OpenAI recusou a OPENAI_API_KEY. Confira o .env.")
    except openai.OpenAIError as error:
        st.error(f"Falha ao gerar embeddings na OpenAI: {error}")
    return None


def show_hits(hits) -> None:
    for position, (chunk, similarity) in enumerate(hits, start=1):
        meta = chunk.metadata
        with st.container(border=True):
            st.markdown(f"**[{position}] Chunk #{meta['chunk']}** · similaridade {similarity:.3f}")
            st.caption(f"{meta['fonte']}, página {meta['pagina']}")
            st.text(chunk.page_content)


def escape_markdown(text: str) -> str:
    """Desativa fórmulas e imagens na resposta, caractere a caractere por causa do streaming.

    '$' evita que 'R$ 10 ... R$ 20' vire LaTeX. '!' impede imagens: o navegador as buscaria
    sozinho, e um PDF malicioso poderia usar o endereço para vazar dados. Usa a entidade HTML
    porque uma barra invertida poderia ser anulada por outra vinda do modelo.
    """
    return text.replace("$", r"\$").replace("!", "&#33;")


fingerprint = docs_fingerprint()
chunk_key = (fingerprint, settings.chunk_size, settings.chunk_overlap)

st.title("Xperiun RAG")
if not fingerprint:
    st.error("Nenhum PDF encontrado em docs/.")
    st.stop()

pages, unreadable = get_pages(fingerprint)
chunks = get_chunks(*chunk_key)
sources = sorted({page.metadata["fonte"] for page in pages})

ignored = [p.name for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() != ".pdf"]
if ignored:
    st.warning(f"Arquivos ignorados, pois só PDFs são lidos: {', '.join(ignored)}")
empty = [f"{p.metadata['fonte']} (página {p.metadata['pagina']})" for p in pages if not p.page_content]
if empty:
    st.warning(f"Páginas sem texto extraível, fora da busca: {', '.join(empty)}")

if unreadable:
    st.warning(f"PDFs que não puderam ser lidos, fora da busca: {', '.join(unreadable)}")
if not chunks:
    st.error("Nenhum texto pôde ser extraído dos PDFs de docs/.")
    st.stop()

tab_docs, tab_chunks, tab_search, tab_chat = st.tabs(
    ["1. Documentos", "2. Chunks", "3. Busca semântica", "4. Chat"]
)

with tab_docs:
    source = st.selectbox("Documento", sources)
    st.caption("Texto extraído do PDF, antes de ser dividido em chunks.")
    for page in pages:
        if page.metadata["fonte"] == source:
            with st.container(border=True):
                st.markdown(f"**Página {page.metadata['pagina']}**")
                st.text(page.page_content)

with tab_chunks:
    columns = st.columns(4)
    columns[0].metric("Chunks gerados", len(chunks))
    columns[1].metric("Documentos", len(sources))
    columns[2].metric("Tamanho máximo", f"{settings.chunk_size} caracteres")
    columns[3].metric(f"Overlap ({settings.chunk_overlap_percent}%)", f"{settings.chunk_overlap} caracteres")

    chosen = st.multiselect("Filtrar por documento", sources, placeholder="Todos os documentos")
    visible = [c for c in chunks if not chosen or c.metadata["fonte"] in chosen]
    st.caption(f"{len(visible)} chunks na lista. Marque as linhas para ler o texto completo.")
    table = st.dataframe(
        [
            {
                "Chunk": c.metadata["chunk"],
                "Documento": c.metadata["fonte"],
                "Página": c.metadata["pagina"],
                "Caracteres": len(c.page_content),
                "Texto": c.page_content,
            }
            for c in visible
        ],
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        # A chave muda com o filtro para a seleção não apontar para outra linha.
        key=f"chunks-{'|'.join(chosen)}",
    )
    for row in table.selection.rows:
        chunk = visible[row]
        with st.container(border=True):
            st.markdown(f"**Chunk #{chunk.metadata['chunk']}**")
            st.caption(f"{chunk.metadata['fonte']}, página {chunk.metadata['pagina']}")
            st.text(chunk.page_content)

with tab_search:
    st.caption(f"Traz os {settings.top_k} chunks mais similares à pergunta, sem usar IA generativa.")
    if not settings.openai_api_key:
        st.info("Preencha OPENAI_API_KEY no .env e recarregue a página para usar a busca.")
    with st.form("busca"):
        query = st.text_input("Pergunta")
        submitted = st.form_submit_button("Buscar", disabled=not settings.openai_api_key)
    if submitted and query.strip():
        st.session_state.search_hits = run_search(query.strip())
    if st.session_state.get("search_hits"):
        show_hits(st.session_state.search_hits)

def show_tokens(number, tokens):
    if not tokens:
        st.caption(f"Resposta {number} · Consumo indisponível")
        return
    st.caption(
        f"Resposta {number} · {tokens['input'] + tokens['output']} tokens "
        f"({tokens['input']} de entrada e {tokens['output']} de saída)"
    )


with tab_chat:
    missing = [
        name
        for name, value in [
            ("OPENAI_API_KEY", settings.openai_api_key),
            ("ANTHROPIC_API_KEY", settings.anthropic_api_key),
        ]
        if not value
    ]
    if missing:
        st.info(f"Preencha {' e '.join(missing)} no .env e recarregue a página para usar o chat.")
    st.caption("Cada pergunta é independente: o chat não usa as perguntas anteriores como contexto.")
    with st.expander("System prompt"):
        st.text(SYSTEM_PROMPT)

    history = st.session_state.setdefault("history", [])
    for number, turn in enumerate(history, 1):
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            show_hits(turn["hits"])
            st.markdown(turn["answer"])
            show_tokens(number, turn.get("tokens"))

    question = st.chat_input("Pergunte sobre os documentos da Xperiun", disabled=bool(missing))
    if question and question.strip():
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            hits = run_search(question)
            if hits:
                show_hits(hits)
                found = [chunk for chunk, _ in hits]
                with st.expander("Mensagem enviada ao Claude"):
                    st.text(build_user_message(question, found))
                client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
                try:
                    tokens = {}
                    answer = st.write_stream(
                        escape_markdown(text)
                        for text in stream_answer(client, settings.claude_model, question, found, tokens=tokens)
                    )
                    history.append({"question": question, "hits": hits, "answer": answer, "tokens": tokens})
                    show_tokens(len(history), tokens)
                except GenerationError as error:
                    st.error(str(error))

    rows = [
        {"Resposta": str(number), "Entrada": t["input"], "Saída": t["output"]}
        for number, turn in enumerate(history, 1)
        if (t := turn.get("tokens"))
    ]
    if rows:
        st.subheader("Tokens por resposta")
        st.caption("Consumo do Claude nesta sessão. A entrada inclui o prompt, a pergunta e os trechos recuperados.")
        st.bar_chart(rows, x="Resposta", y=["Entrada", "Saída"], stack=True, sort=False,
                     y_label="Tokens", color=["#3478C0", "#E78A35"])
