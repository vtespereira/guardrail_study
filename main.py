from langchain.messages import HumanMessage

from graph import build_graph


def main():
    agent = build_graph()

    print("=" * 60)
    print("  Guardrail Study - Multi-Agent System")
    print("=" * 60)
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() == "exit":
            print("Goodbye!")
            break

        print(f"\n{'='*60}")
        print(f"[FLUXO] Nova mensagem recebida do usuário")
        print(f"[FLUXO] Iniciando pipeline: Guardrail de entrada → Supervisor → Guardrail de saída")

        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=user_input)]}
            )
            response = result["messages"][-1]
            print(f"\n[FLUXO] Pipeline concluído — entregando resposta ao usuário")
            print(f"{'='*60}")
            print(f"\nAssistant: {response.content}\n")

        except Exception as e:
            print(f"\n[ERRO] {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()