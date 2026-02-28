import os
import requests
from dotenv import load_dotenv

# Lightweight RAG: read text files and query NVIDIA API directly.

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError(
        "NVIDIA_API_KEY not found. Create a .env file with: NVIDIA_API_KEY=nvapi-YOUR_KEY_HERE"
    )
# point at the full chat/completions endpoint to avoid 404s
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "microsoft/phi-4-multimodal-instruct"


def nvidia_chat(messages, model=None, temperature=0.30, max_tokens=8192, top_p=0.70, stream=False):
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    payload = {
        "model": model or NVIDIA_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "stream": stream,
    }
    resp = requests.post(NVIDIA_BASE_URL, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()


class RAGSystem:
    def __init__(self, data_dir="./data"):
        self.data_dir = data_dir
        self.documents = []
        self._load_documents()

    def _load_documents(self):
        if not os.path.isdir(self.data_dir):
            return
        for fname in os.listdir(self.data_dir):
            if fname.endswith((".md", ".txt", ".yml")):
                path = os.path.join(self.data_dir, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        self.documents.append(f.read())
                except Exception as e:
                    print(f"Error reading {fname}: {e}")

    def query(self, question: str) -> str:
        if not self.documents:
            return "RAG system not initialized or no documents available."
        context = "\n\n".join(self.documents)
        prompt = (
            "Tu es un expert conseiller FinOps. "
            "Réponds strictement en français, en te basant sur le contexte fourni.\n"
            f"Contexte:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        resp = nvidia_chat([{"role": "user", "content": prompt}])
        return resp["choices"][0]["message"]["content"]


if __name__ == "__main__":
    rag = RAGSystem()
    print(rag.query("What is the main topic of the documents?"))

