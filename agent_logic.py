import os
from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_groq import ChatGroq
from langchain_classic.prompts import PromptTemplate
from tools import knowledge_base_search, web_search, calculator

# Load environment variables from .env file
load_dotenv()

# Note: In production, use environment variables for API keys.

class AgenticRAG:
    def __init__(self, model_name="llama-3.3-70b-versatile"):
        self.llm = ChatGroq(model=model_name)
        self.tools = [knowledge_base_search, web_search, calculator]
        
        # ReAct Agent Setup - Stable version
        self.react_prompt = PromptTemplate.from_template("""
        You are an expert "Conseiller financier Cloud intelligent" (Intelligent Cloud Financial Advisor).
        Your goal is to help optimize Cloud costs (especially GCP) using the FinOps Foundation framework.
        
        You have access to the following tools:
        {tools}

        Use the following strict internal format:

        Question: the input question you must answer
        Thought: describe your reasoning here. Avoid repeating the "Question:" tag.
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action. If using the calculator, use DOT (.) as decimal separator (e.g. 0.5 + 0.5).
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer in FRENCH (en français), clear and detailed as a FinOps advisor.

        Begin!

        Question: {input}
        Thought: {agent_scratchpad}
        """)
        
        self.agent = create_react_agent(self.llm, self.tools, self.react_prompt)
        self.agent_executor = AgentExecutor(agent=self.agent, tools=self.tools, verbose=True, handle_parsing_errors=True)

    def plan(self, query: str) -> list:
        """Planner: Décompose une requête complexe en étapes simples."""
        planner_prompt = f"""
        En tant qu'expert FinOps, analyse la question suivante : {query}
        Décompose-la en 1 à 3 étapes de recherche ou de calcul si elle est complexe.
        Si la question est simple, répète-la comme une seule étape.
        Réponds uniquement avec les étapes, une par ligne, commençant par -
        """
        response = self.llm.invoke(planner_prompt)
        steps = [s.strip("- ") for s in response.content.split("\n") if s.strip()]
        return steps

    def reflect(self, question: str, answer: str) -> str:
        """Reflection: Revérifie la réponse pour s'assurer qu'elle suit les principes FinOps."""
        reflection_prompt = f"""
        Tu es un réviseur critique expert en FinOps.
        Question Originale : {question}
        Réponse de l'Agent : {answer}
        
        Évalue cette réponse. Est-elle précise, complète et basée sur le framework FinOps ?
        Si elle est correcte, dis 'La réponse est robuste.' suivi de la réponse originale.
        Si elle manque de précision ou de calculs, fournis une version améliorée et plus "FinOps".
        """
        response = self.llm.invoke(reflection_prompt)
        return response.content

    def execute_with_planning_and_reflection(self, query: str):
        import time 
        print(f"\n--- Planning Phase ---")
        steps = self.plan(query)
        print(f"Steps planned: {steps}")
        
        partial_answers = []
        for step in steps:
            print(f"\n--- Executing Step: {step} ---")
            # Throttle to avoid 429 (Too Many Requests) on some models
            time.sleep(1) 
            # Execute each step using the ReAct agent
            res = self.agent_executor.invoke({"input": step})
            partial_answers.append(res["output"])
        
        combined_answer = "\n".join(partial_answers)
        
        print(f"\n--- Reflection Phase ---")
        time.sleep(1)
        final_reflected_answer = self.reflect(query, combined_answer)
        return final_reflected_answer

if __name__ == "__main__":
    agent = AgenticRAG()
    user_query = "What is RAG and can you calculate the square root of 256 for me?"
    result = agent.execute_with_planning_and_reflection(user_query)
    print(f"\n--- FINAL ANSWER ---\n{result}")
