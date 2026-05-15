from langchain.tools import tool
from langchain_openai import AzureOpenAIEmbeddings
from elasticsearch import Elasticsearch

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
    ELASTICSEARCH_URL,
    ELASTICSEARCH_INDEX,
    ELASTICSEARCH_API_KEY,
    ELASTICSEARCH_VERIFY_CERTS
)


class NormalizedEmbedding:
    """Wrapper que normaliza embeddings para COSINE estável (0..1)."""

    def __init__(self, base):
        self.base = base

    @staticmethod
    def _norm(v):
        import math

        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_query(self, text: str):
        return self._norm(self.base.embed_query(text))


embeddings = NormalizedEmbedding(
    AzureOpenAIEmbeddings(
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )
)

es_client = Elasticsearch(
    ELASTICSEARCH_URL,
    api_key=ELASTICSEARCH_API_KEY,
    verify_certs=ELASTICSEARCH_VERIFY_CERTS
)


@tool
def search_knowledge_base(query: str) -> str:
    """Searches the knowledge base for relevant information to answer questions."""
    print(f"\n  [TOOL] search_knowledge_base chamada")
    print(f"  [TOOL] Consulta: {query!r}")

    print(f"  [TOOL] Gerando embedding da consulta...")
    query_vector = embeddings.embed_query(query)

    print(f"  [TOOL] Buscando documentos no Elasticsearch (índice: {ELASTICSEARCH_INDEX})...")
    response = es_client.search(
        index=ELASTICSEARCH_INDEX,
        knn={
            "field": "text_embedding",
            "query_vector": query_vector,
            "k": 5,
            "num_candidates": 100,
            "filter": {"bool": {"must": [
                {"match_phrase": {'metadata.account_id': '0300d143-4c24-430c-a259-82e4d437949d'}},
                {"match_phrase": {'metadata.organization_id': '0c454cbb-57f0-4f80-a423-5e1cb6d7c318'}},
            ]}}
        },
        source=["text", "metadata"]
    )

    print(f"ELASTIC RESPONSE: {response["hits"]["hits"]!r}")

    hits = response["hits"]["hits"]
    if not hits:
        print(f"  [TOOL] Nenhum documento relevante encontrado na base de conhecimento")
        return "No relevant documents found in the knowledge base."

    print(f"  [TOOL] {len(hits)} documento(s) encontrado(s):")
    results = []
    for i, hit in enumerate(hits, 1):
        source = hit["_source"]
        score = hit["_score"]
        title = source.get("metadata", {}).get("filename", "Sem título")
        content = source.get("text", "")
        print(f"    [{i}] Score: {score:.4f} | Título: {title!r}")
        results.append(f"[Score: {score:.4f}] {title}\n{content}")

    return "\n\n---\n\n".join(results)
