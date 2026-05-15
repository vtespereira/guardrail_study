from langchain.agents import create_agent
from langchain_openai import AzureChatOpenAI

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_CHAT_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
)
from prompts import load_prompt
from tools import search_knowledge_base

rag_llm = AzureChatOpenAI(
    azure_deployment=AZURE_OPENAI_CHAT_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    temperature=0,
)

rag_agent = create_agent(
    model=rag_llm,
    tools=[search_knowledge_base],
    system_prompt=load_prompt("rag_agent.txt"),
    name="rag_agent",
)
