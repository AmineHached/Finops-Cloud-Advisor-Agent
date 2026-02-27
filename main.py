from agent_logic import AgenticRAG

def main():
    agent = AgenticRAG()
    print("Bienvenue dans votre Base de Connaissances FinOps (FinOps Brain) !")
    print("Je suis votre Conseiller financier Cloud intelligent.")
    print("J'utilise le Planning, ReAct (Reason-Act), et la Reflection pour vous aider.")
    print("Tapez 'exit' pour quitter.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        try:
            print("\nProcessing your request...")
            result = agent.execute_with_planning_and_reflection(user_input)
            print(f"\n--- FINAL ANSWER ---\n{result}\n")
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
