from agent_logic import AgenticRAG

def test_web_search_trigger():
    agent = AgenticRAG()
    # Asking about a very recent or upcoming event that definitely isn't in a static framework document
    query = "Quelles sont les dates de la conférence FinOps X en 2025 et où aura-t-elle lieu ?"
    print(f"\n--- TESTING WEB SEARCH TRIGGER ---")
    print(f"Query: {query}")
    result = agent.execute_with_planning_and_reflection(query)
    print(f"\n--- FINAL ANSWER ---\n{result}")

if __name__ == "__main__":
    test_web_search_trigger()
