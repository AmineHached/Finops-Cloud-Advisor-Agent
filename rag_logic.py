import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_classic.document_loaders import TextLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables from .env file
load_dotenv()

class RAGSystem:
    def __init__(self, data_dir="./data", model_name="llama-3.1-8b-instant"):
        self.data_dir = data_dir
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.llm = ChatGroq(model=self.model_name)
        self.db = None
        self.qa_chain = None
        
        self._initialize_system()

    def _initialize_system(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        # Load multiple file types from data directory
        documents = []
        for file in os.listdir(self.data_dir):
            if file.endswith((".md", ".txt", ".yml")):
                try:
                    loader = TextLoader(os.path.join(self.data_dir, file), encoding='utf-8')
                    documents.extend(loader.load())
                except Exception as e:
                    print(f"Error loading {file}: {e}")

        if not documents:
            print(f"Warning: No documents found in {self.data_dir}")
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)

        # Force rebuild if data changes? For now, we'll overwrite the index
        self.db = FAISS.from_documents(texts, self.embeddings)
        self.db.save_local("faiss_index")

        # Setup QA Chain with FinOps Intelligent Advisor persona
        prompt_template = """
        You are an expert "Conseiller financier Cloud intelligent" (Intelligent Cloud Financial Advisor).
        Your mission is to provide zero-hallucination guidance on GCP cost reduction, FinOps governance, and cloud optimization
        based strictly on the official FinOps Foundation Framework and the provided context.

        Rules:
        1. Base your answers strictly on the provided context. 
        2. If the context doesn't contain the answer, say "Désolé, je ne trouve pas cette information dans ma base de connaissances FinOps."
        3. Use formal and professional language.
        4. Focus on ROI, TCO, efficiency, and cost optimization rules (e.g. sustained use discounts, rightsizing, waste reduction).

        Context:
        {context}

        Question: {question}
        Answer:
        """
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.db.as_retriever(search_kwargs={"k": 8}), # Increased k for more comprehensive FinOps context
            chain_type_kwargs={"prompt": prompt},
        )

    def query(self, question: str) -> str:
        if not self.qa_chain:
            return "RAG system not initialized."
        # Use invoke instead of __call__
        result = self.qa_chain.invoke({"query": question})
        return result["result"]

if __name__ == "__main__":
    # Use a more robust model to avoid parsing errors
    rag = RAGSystem(model_name="llama-3.3-70b-versatile")
    print(rag.query("What is the main topic of the documents?"))
