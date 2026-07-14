"""
examples/run_agent.py

End-to-end demo of the agent framework.
Choose the provider from the terminal and run a few sample queries.
"""

from agent.agent_runner import AgentRunner
from core.registry import build_default_registry
from core.router import Router
from tools.registry import build_default_registry as build_default_tools


def main():
    provider_registry = build_default_registry()
    router = Router(provider_registry)
    tool_registry = build_default_tools()

    agent = AgentRunner(
        router=router,
        tool_registry=tool_registry,
        max_iterations=5,
    )

    # ----- Choose provider -----

    providers = provider_registry.names()

    print("\nAvailable providers:\n")

    for i, provider in enumerate(providers, start=1):
        print(f"{i}. {provider}")

    choice = int(input("\nChoose provider: "))

    provider_name = providers[choice - 1]

    print(f"\nUsing provider: {provider_name}\n")
    # ----- Queries -----

    queries = [
        "What is (15/100)*340?",
        "What's the weather in Chennai?",
        "Tell me a joke.",
    ]

    for q in queries:
        print("=" * 60)
        print("USER:", q)

        result = agent.run(
            q,
            provider_name=provider_name,
        )

        print("FINAL ANSWER:", result.final_text)
        print("TOOL CALLS MADE:", result.tool_calls_made)
        print("ITERATIONS USED:", result.iterations_used)


if __name__ == "__main__":
    main()