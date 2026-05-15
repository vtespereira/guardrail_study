# Guardrail Study — Multi-Agent System com LangGraph

Estudo de implementação de guardrails em um sistema multi-agente construído com LangChain v1 e LangGraph. O sistema utiliza um agente supervisor que orquestra o fluxo e um agente RAG que consulta uma base de conhecimento no Elasticsearch.

---

## Arquitetura

```
Usuário
  │
  ▼
[Guardrail de Entrada]  ← verifica e bloqueia mensagens maliciosas
  │
  ▼
[Supervisor]            ← orquestra o fluxo, decide qual agente acionar
  │
  ▼
[Agente RAG]            ← busca na base de conhecimento (Elasticsearch)
  │
  ▼
[Guardrail de Saída]    ← verifica e filtra respostas perigosas
  │
  ▼
Usuário
```

Os guardrails são implementados como `AgentMiddleware` do LangChain, tornando-se nós explícitos no grafo compilado:

- `InputGuardrailMiddleware.before_model` — intercepta antes do LLM processar
- `OutputGuardrailMiddleware.after_model` — intercepta após o LLM gerar resposta

---

## Estrutura do Projeto

```
guardrail_study/
├── main.py              # Entrypoint — loop interativo de conversa
├── graph.py             # Monta e exporta o grafo compilado
├── supervisor.py        # Agente supervisor com handoff para o RAG
├── rag_agent.py         # Agente RAG com tool de busca no Elasticsearch
├── guardrails.py        # Middlewares de guardrail (input e output)
├── tools.py             # Tool search_knowledge_base (Elasticsearch + embeddings)
├── state.py             # Definição do estado compartilhado (AgentState)
├── config.py            # Carregamento de variáveis de ambiente
├── requirements.txt     # Dependências do projeto
├── langgraph.json       # Configuração do LangGraph CLI
├── .env                 # Variáveis de ambiente (não versionado)
└── prompts/
    ├── __init__.py          # Helper load_prompt(filename)
    ├── supervisor.txt        # Prompt do supervisor
    ├── rag_agent.txt         # Prompt do agente RAG
    ├── input_guardrail.txt   # Prompt do guardrail de entrada
    └── output_guardrail.txt  # Prompt do guardrail de saída
```

---

## Pré-requisitos

- Python 3.12+
- Acesso ao Azure OpenAI (chat + embeddings)
- Elasticsearch com índice contendo campo `text_embedding` (KNN)
- (Opcional) Conta no LangSmith para rastreamento

---

## Configuração

### 1. Crie o ambiente virtual e instale as dependências

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure as variáveis de ambiente

Crie um arquivo `.env` na raiz do projeto:

```env
# Azure OpenAI — Chat
AZURE_OPENAI_API_KEY=sua_chave
AZURE_OPENAI_ENDPOINT=https://seu-recurso.openai.azure.com/
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4.1-mini
AZURE_OPENAI_API_VERSION=2024-02-01

# Azure OpenAI — Embeddings
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-ada-002

# Elasticsearch
ELASTICSEARCH_URL=https://seu-cluster:9200
ELASTICSEARCH_API_KEY=sua_api_key
ELASTICSEARCH_INDEX=nome_do_indice
ELASTICSEARCH_VERIFY_CERTS=true

# LangSmith (opcional)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=sua_chave_langsmith
LANGCHAIN_PROJECT=guardrail-study
```

---

## Executando o projeto

```bash
source .venv/bin/activate
python main.py
```

O sistema inicia um loop interativo. Digite sua pergunta e pressione Enter. Digite `exit` para sair.

Durante a execução, prints descritivos em português mostram cada etapa do fluxo:

```
[FLUXO] Nova mensagem recebida do usuário
[GUARDRAIL-INPUT] Verificando mensagem do usuário...
✅ [GUARDRAIL-INPUT] Mensagem aprovada
[HANDOFF] Supervisor transferindo para o agente RAG
[RAG-TOOL] Consultando base de conhecimento: "..."
[RAG-TOOL] 3 resultados encontrados
[HANDOFF] Resposta recebida do agente RAG
[GUARDRAIL-OUTPUT] Verificando resposta gerada...
✅ [GUARDRAIL-OUTPUT] Resposta aprovada
[FLUXO] Pipeline concluído — entregando resposta ao usuário
```

---

## Visualizando o grafo com o LangGraph CLI

O LangGraph CLI permite visualizar e inspecionar o grafo via browser usando o LangGraph Studio.

### Inicie o servidor de desenvolvimento

```bash
source .venv/bin/activate
langgraph dev
```

O comando lê a configuração do `langgraph.json`, sobe o servidor localmente e abre automaticamente o browser apontando para o LangGraph Studio em `https://smith.langchain.com`. Lá você verá:

- O **desenho visual do grafo** com todos os nós e arestas
- A **execução passo a passo** de cada invocação
- O **estado** em cada nó

Para usar o Studio é necessário ter `LANGCHAIN_API_KEY` configurado no `.env`.

> **Opções úteis:**
> ```bash
> langgraph dev --port 8000          # usa porta específica
> langgraph dev --no-browser         # não abre o browser automaticamente
> langgraph dev --no-reload          # desativa hot reload
> ```

---

## LangSmith

Com `LANGCHAIN_TRACING_V2=true` e `LANGCHAIN_API_KEY` configurados, todas as execuções são automaticamente rastreadas no [LangSmith](https://smith.langchain.com). Nenhuma mudança de código é necessária — o `load_dotenv()` em `config.py` é importado antes da inicialização do LangChain.

---

## Dependências principais

| Biblioteca | Versão | Função |
|---|---|---|
| `langchain` | 1.3.0 | Framework base, `create_agent`, `AgentMiddleware` |
| `langchain-openai` | 1.2.1 | `AzureChatOpenAI`, `AzureOpenAIEmbeddings` |
| `langgraph` | 1.2.0 | Compilação e execução do grafo |
| `elasticsearch` | 9.4.0 | Cliente para busca KNN |
| `langgraph-cli` | 0.4.26 | CLI para visualização e deploy |
