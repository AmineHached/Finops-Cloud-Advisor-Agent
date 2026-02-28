import os
from agent_logic import AgenticRAG

def get_image_path() -> str:
    """Optionally prompt the user for an image file path to attach to the query."""
    raw = input("Image (chemin local, ou Entrée pour ignorer): ").strip().strip('"')
    # remove surrounding quotes which users may paste from path dialogs
    if not raw:
        return None
    if not os.path.isfile(raw):
        print(f"Fichier introuvable: {raw}. Poursuite sans image.")
        return None
    return raw


def main():
    agent = AgenticRAG()
    print("Bienvenue dans votre Base de Connaissances FinOps (FinOps Brain) !")
    print("Je suis votre Conseiller financier Cloud intelligent.")
    print("J'utilise le Planning, ReAct (Reason-Act), et la Reflection pour vous aider.")
    print("Modèle : microsoft/phi-4-multimodal-instruct (texte + image)")
    print("Vous pouvez joindre une image à votre question pour une analyse multimodale.")
    print("Tapez 'exit' pour quitter.\n")
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            break
        if not user_input:
            continue

        # Optional: attach an image to the query
        image_path = get_image_path()
        
        try:
            print("\nProcessing your request...")
            result = agent.execute_with_planning_and_reflection(
                user_input, image_path=image_path
            )
            print(f"\n--- FINAL ANSWER ---\n{result}\n")
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
