# Xperiun RAG

Documentação: [guia de uso](documentacao/GUIA.md), [arquitetura](documentacao/ARQUITETURA.md) e [configuração e operação](documentacao/OPERACAO.md).

Chat interno sobre os documentos de `docs/`, com cada etapa do RAG visível na tela.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/), que cria o ambiente isolado em `.venv` com Python 3.12.

1. Copie `.env.example` para `.env` e preencha `OPENAI_API_KEY` e `ANTHROPIC_API_KEY`.
2. Rode `uv run streamlit run app.py`.

Sem as chaves, as abas Documentos e Chunks já funcionam. Testes: `uv run pytest`.

## Etapas

| Aba | O que mostra | Código |
|---|---|---|
| 1. Documentos | Texto extraído de cada PDF | `rag/ingest.py` |
| 2. Chunks | Total de chunks, filtro e seleção | `rag/ingest.py` |
| 3. Busca semântica | Os 3 chunks mais similares, sem IA generativa | `rag/retrieval.py` |
| 4. Chat | Os 3 chunks e depois a resposta do Claude | `rag/generation.py` |

O Chroma fica só na memória: os embeddings são refeitos quando a aplicação reinicia ou quando um
PDF de `docs/` muda. O conteúdo dos documentos vai para a OpenAI (embeddings), e os trechos
recuperados vão para a Anthropic (resposta).
