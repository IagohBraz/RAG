# Configuração e operação

## Variáveis de ambiente

| Variável | Padrão | Função |
|---|---|---|
| `OPENAI_API_KEY` | Vazio | Credencial para embeddings de documentos e perguntas. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings. |
| `ANTHROPIC_API_KEY` | Vazio | Credencial para geração. |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Identificador do modelo de geração configurado. |
| `CHUNK_SIZE` | `350` | Tamanho máximo configurado dos chunks, em caracteres. |
| `CHUNK_OVERLAP_PERCENT` | `15` | Percentual usado para calcular a sobreposição. |
| `TOP_K` | `3` | Quantidade solicitada de resultados. |

O carregamento usa `load_dotenv(..., override=True)`: os valores presentes no `.env` substituem os do ambiente. Valores vazios usam os padrões do código. Os campos numéricos são convertidos para inteiros; não há validação completa de faixas na configuração. Use tamanho positivo, sobreposição entre zero e menos de 100% e K positivo.

## Dados e serviços externos

Os textos dos chunks são enviados à OpenAI para gerar embeddings. As perguntas também passam pelo serviço de embeddings. A Anthropic recebe a pergunta e os trechos selecionados para gerar a resposta. Essas operações dependem de conexão, credenciais e disponibilidade dos provedores e podem gerar cobranças.

O código não implementa autenticação de usuários na interface. O índice é um recurso em cache do processo Streamlit. A implementação atual é uma aplicação local; a documentação não caracteriza uma implantação de produção.

Mantenha credenciais no `.env`, ignorado pelo Git, e publique apenas exemplos sem chaves. A documentação pública descreve o funcionamento sem reproduzir contratos, políticas ou contexto corporativo de entrada.

## Diagnóstico

| Sintoma | Verificação |
|---|---|
| Nenhum PDF encontrado | Coloque arquivos `.pdf` diretamente em `docs/`. |
| Página sem texto extraível | Confira se o PDF exige OCR. Páginas vazias ficam fora da busca. |
| Busca desabilitada | Preencha `OPENAI_API_KEY` e recarregue a página. |
| Chat desabilitado | Preencha ambas as chaves e recarregue a página. |
| Autenticação recusada | Confira a credencial do provedor indicado na mensagem. |
| Erro de modelo na geração | Confira o identificador e os parâmetros aceitos pela API na sua conta. |
| Limite de uso atingido | Aguarde e confira os limites da conta do provedor. |
| Resposta sem informação suficiente | Confira os trechos e a presença da informação nos PDFs. |

Após trocar a chave de embeddings, reinicie o processo: a chave da API é excluída da chave de cache do índice.

## Verificação do projeto

```powershell
uv run pytest
```

Os testes existentes verificam extração, manutenção de dados de tabelas, chunking, ordenação da busca, montagem da mensagem de geração, tratamento de falhas e fluxos da interface. Usam embeddings locais e cliente Claude simulado; não comprovam a qualidade dos embeddings da OpenAI nem a disponibilidade real do modelo Anthropic. Parte dos testes depende dos PDFs locais e de seu conteúdo específico.

O repositório inclui o código da aplicação, testes e documentos de entrada.
