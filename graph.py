from supervisor import supervisor


def build_graph():
    """Returns the supervisor agent (compiled graph with guardrail middleware).

    The supervisor is created with `create_agent` and already includes:
    - Handoff tool (transfer_to_rag_agent) for delegating to the RAG agent
    - InputGuardrailMiddleware (before_model hook)
    - OutputGuardrailMiddleware (after_model hook)
    """
    return supervisor
