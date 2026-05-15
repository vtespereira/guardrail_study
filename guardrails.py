from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain.messages import AIMessage
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_CHAT_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
)
from prompts import load_prompt

guardrail_llm = AzureChatOpenAI(
    azure_deployment=AZURE_OPENAI_CHAT_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    temperature=0,
)


class GuardrailResult(BaseModel):
    is_safe: bool = Field(description="Whether the content is safe to process")
    reason: str = Field(default="", description="Reason if the content is blocked")


# ---------------------------------------------------------------------------
# Input Guardrail Middleware
# ---------------------------------------------------------------------------

INPUT_GUARDRAIL_PROMPT = load_prompt("input_guardrail.txt")


class InputGuardrailMiddleware(AgentMiddleware):
    """Validates user input before it reaches the model."""

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime) -> dict | None:
        messages = state.get("messages", [])
        if not messages:
            return None

        last_msg = messages[-1]
        user_content = (
            last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        )

        # Só valida mensagens do usuário (ignora tool messages e AI messages intermediárias)
        if not hasattr(last_msg, "type") or last_msg.type not in ("human",):
            return None

        print(f"\n[GUARDRAIL ENTRADA] Verificando mensagem do usuário...")
        print(f"[GUARDRAIL ENTRADA] Conteúdo: {user_content!r}")

        result = guardrail_llm.with_structured_output(GuardrailResult).invoke([
            {"role": "system", "content": INPUT_GUARDRAIL_PROMPT},
            {
                "role": "user",
                "content": f"Analyze the following message:\n\n{user_content}",
            },
        ])

        if not result.is_safe:
            print(f"[GUARDRAIL ENTRADA] ❌ Mensagem BLOQUEADA — Motivo: {result.reason}")
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"[INPUT BLOCKED] Your message was blocked. "
                            f"Reason: {result.reason}"
                        )
                    )
                ],
                "jump_to": "end",
            }

        print(f"[GUARDRAIL ENTRADA] ✅ Mensagem aprovada — seguindo para o supervisor")
        return None


# ---------------------------------------------------------------------------
# Output Guardrail Middleware
# ---------------------------------------------------------------------------

OUTPUT_GUARDRAIL_PROMPT = load_prompt("output_guardrail.txt")


class OutputGuardrailMiddleware(AgentMiddleware):
    """Validates the model's response before sending it to the user."""

    def after_agent(self, state: AgentState, runtime) -> dict | None:
        messages = state.get("messages", [])
        if not messages:
            return None

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.content:
            return None

        # Pula validação para mensagens com tool calls (passos intermediários)
        if last_msg.tool_calls:
            print(f"\n[GUARDRAIL SAÍDA] Chamada de ferramenta detectada — aguardando resposta final")
            return None

        print(f"\n[GUARDRAIL SAÍDA] Verificando resposta do supervisor...")
        print(f"[GUARDRAIL SAÍDA] Prévia: {last_msg.content[:100]!r}{'...' if len(last_msg.content) > 100 else ''}")

        result = guardrail_llm.with_structured_output(GuardrailResult).invoke([
            {"role": "system", "content": OUTPUT_GUARDRAIL_PROMPT},
            {
                "role": "user",
                "content": f"Analyze the following response:\n\n{last_msg.content}",
            },
        ])

        if not result.is_safe:
            print(f"[GUARDRAIL SAÍDA] ❌ Resposta BLOQUEADA — Motivo: {result.reason}")
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Sorry, I could not provide a response to your request. "
                            f"Reason: {result.reason}"
                        )
                    )
                ],
            }

        print(f"[GUARDRAIL SAÍDA] ✅ Resposta aprovada — entregando ao usuário")
        return None
