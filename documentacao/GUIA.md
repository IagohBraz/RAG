# Guia de uso

O projeto implementa um chat para consultar documentos internos da Xperiun. O público previsto no PRD inclui vendas, pós-vendas, compliance, compras e lideranças. A interface permite conferir os trechos encontrados antes da resposta.

## Preparação

O código requer Python >=3.11 e <3.14. O fluxo local usa uv e ambiente isolado em `.venv`.

Na raiz do projeto, execute no PowerShell:

```powershell
Copy-Item .env.example .env
uv sync
uv run streamlit run app.py
```

Preencha as credenciais no `.env`. Para visualizar documentos e chunks, as chaves não são necessárias. A busca requer `OPENAI_API_KEY`; o chat requer também `ANTHROPIC_API_KEY`.

Adicione PDFs com extensão `.pdf` diretamente em `docs/`. O aplicativo não procura em subpastas. O conteúdo de `contexto/` não é carregado automaticamente pelo pipeline. Sem PDFs, a interface interrompe a execução com uma mensagem.

## Navegação

| Aba | Uso |
|---|---|
| Documentos | Selecione um PDF e confira o texto extraído por página. |
| Chunks | Confira a quantidade, filtre por documento e selecione linhas para ler os trechos. |
| Busca semântica | Digite uma pergunta para recuperar os trechos mais similares, sem gerar resposta. |
| Chat | Digite uma pergunta; confira os trechos exibidos e depois a resposta transmitida pelo Claude. |

Cada resultado informa fonte, página, número do chunk e similaridade. O padrão é recuperar três trechos. O chat mostra também o system prompt e a mensagem enviada ao modelo. O histórico aparece na sessão, mas perguntas anteriores não são enviadas como contexto de novas respostas.

## Limites

PDFs digitalizados sem texto exigem OCR externo: não há OCR implementado. A similaridade ordena os resultados e não representa probabilidade de a resposta estar correta. Não há limiar mínimo de relevância na busca.

O prompt orienta a responder somente com os trechos, citar referências como `[1]` e informar quando falta informação. Essas instruções não garantem precisão; confira os documentos antes de tomar decisões.

Os arquivos corporativos de entrada não acompanham esta publicação da documentação.
