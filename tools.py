from langchain.tools import tool
from duckduckgo_search import DDGS
from rag_logic import RAGSystem

# Initialize the RAG system
rag_sys = RAGSystem()

@tool
def knowledge_base_search(query: str) -> str:
    """Useful for searching the internal FinOps Foundation knowledge base. 
    Use this for any question about cloud cost optimization, governance, and FinOps best practices."""
    # Use invoke instead of __call__
    return rag_sys.query(query)

@tool
def web_search(query: str) -> str:
    """Useful for searching the internet for real-time information, 
    news, or topics not covered in the internal knowledge base."""
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=3)
        return "\n".join([f"{r['title']}: {r['body']}" for r in results])
    except Exception as e:
        return f"Erreur lors de la recherche web: {str(e)}"

@tool
def calculator(expression: str) -> str:
    """Useful for performing mathematical calculations. 
    Input should be a string expression like '2 + 2'. 
    Always use dot (.) as decimal separator."""
    try:
        # Robustness: strip quotes and replace common French decimal separator (,) with dot (.)
        clean_expr = expression.strip("'\" ").replace(",", ".")
        # Note: Using eval can be dangerous, but for this demo it's a simple way to implement a calculator.
        return str(eval(clean_expr, {"__builtins__": None}, {}))
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"
