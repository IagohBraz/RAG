# Arquitetura

Esta descrição corresponde ao código local revisado. PRD define o objetivo do produto e SPEC define a implementação esperada.

```mermaid
flowchart TD
    A[PDFs em docs/] --> B[pdfplumber: extração por página]
    B --> C[Limpeza e conversão de tabelas]
    C --> D[LangChain: divisão em chunks]
    D --> E[OpenAI: embeddings]
    E --> F[Chroma em memória]
    Q[Pergunta] --> G[Embedding da pergunta e busca]
    F --> G
    G --> H[Exibição dos K trechos]
    H --> I[Anthropic: prompt, pergunta e trechos]
    I --> J[Resposta em streaming]
```

## Módulos

| Arquivo | Responsabilidade |
|---|---|
| `app.py` | Interface Streamlit, caches, busca e histórico da sessão. |
| `rag/config.py` | Leitura de `.env` e parâmetros. |
| `rag/ingest.py` | Extração, limpeza, tabelas e chunking. |
| `rag/retrieval.py` | Índice efêmero e busca por cosseno. |
| `rag/generation.py` | Prompt, mensagem com referências e streaming da Anthropic. |
| `tests/test_rag.py` | Testes de ingestão, busca, geração e interface. |

## Ingestão e recuperação

Cada página produz um `Document` com metadados `fonte` e `pagina`. A limpeza remove rodapés reconhecidos e reúne linhas do layout. As tabelas são convertidas em linhas com os cabeçalhos repetidos junto aos valores.

O `RecursiveCharacterTextSplitter` divide as páginas com tamanho padrão de 350 caracteres. A sobreposição configurada é 15%, convertida por divisão inteira em 52 caracteres. O corte considera palavras; a sobreposição efetiva pode variar. Cada chunk recebe um número global no processamento.

O índice usa `OpenAIEmbeddings` e uma coleção Chroma com espaço de cosseno. A busca devolve os K resultados e transforma distância em similaridade usando `1 - distância`. O padrão é K=3.

## Cache e ciclo de vida

O fingerprint dos PDFs considera nome, data de modificação e tamanho. Mudanças nesses atributos invalidam os caches correspondentes. Páginas e chunks usam `st.cache_data`; o índice usa `st.cache_resource`. Mudanças nos parâmetros de chunking ou no modelo de embeddings também alteram a chave do índice.

O Chroma usa `EphemeralClient`: não há persistência do índice em disco. Ao reiniciar a aplicação, os embeddings precisam ser gerados novamente quando houver busca. O histórico permanece apenas no estado da sessão Streamlit.

## Geração

O Claude recebe system prompt, pergunta e os trechos recuperados com fonte e página. A chamada usa `max_tokens=16000`, pensamento adaptativo e esforço médio. O código trata falhas de autenticação, limite de uso, conexão, respostas de erro da API, recusa e truncamento.

O identificador padrão `claude-opus-5-5` vem da configuração do projeto. Sua disponibilidade e a compatibilidade dos parâmetros com a conta não foram verificadas em uma chamada real de API durante esta documentação.
