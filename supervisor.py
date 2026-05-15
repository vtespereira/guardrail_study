from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import tool, ToolRuntime
from langchain_openai import AzureChatOpenAI
from langgraph.types import Command

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_CHAT_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
)
from guardrails import InputGuardrailMiddleware, OutputGuardrailMiddleware
from prompts import load_prompt
from rag_agent import rag_agent

supervisor_llm = AzureChatOpenAI(
    azure_deployment=AZURE_OPENAI_CHAT_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    temperature=0,
)

SUPERVISOR_PROMPT = load_prompt("supervisor.txt")


@tool
def transfer_to_rag_agent(
        query: str,
        runtime: ToolRuntime,
) -> Command:
    """Transfer the user's question to the RAG agent for knowledge base lookup."""
    print(f"\n  [HANDOFF] Supervisor transferindo para o agente RAG")
    print(f"  [HANDOFF] Consulta enviada ao RAG: {query!r}")

    result = rag_agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    answer = result["messages"][-1].content

    print(f"  [HANDOFF] Resposta recebida do agente RAG ({len(answer)} caracteres)")

    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=answer,
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        },
    )


supervisor = create_agent(
    model=supervisor_llm,
    tools=[transfer_to_rag_agent],
    system_prompt=SUPERVISOR_PROMPT,
    middleware=[
        InputGuardrailMiddleware(),
        OutputGuardrailMiddleware(),
    ],
    name="supervisor",
)
