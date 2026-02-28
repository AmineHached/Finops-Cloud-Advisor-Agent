# FinOps Cloud Advisor Agent

An intelligent cloud financial optimization advisor powered by agentic RAG (Retrieval-Augmented Generation) that combines LLM reasoning with real-time knowledge search and multimodal analysis.

## What It Does

- **FinOps Intelligence**: Provides expert guidance on cloud cost optimization, resource utilization, and financial governance
- **Agentic ReAct**: Uses reasoning and planning to break down complex queries
- **Multimodal Analysis**: Accepts both text queries and images for comprehensive cloud resource analysis
- **Smart Retrieval**: Combines internal knowledge base with live web search for accurate, up-to-date recommendations
- **Tool Integration**: Built-in tools for knowledge search, web queries, and cost calculations

## Installation

1. **Clone & Navigate**
   ```bash
   cd Finops-Cloud-Advisor-Agent
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Create a `.env` file in the project root:
   ```env
   NVIDIA_API_KEY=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
   NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
   NVIDIA_MODEL=microsoft/phi-4-multimodal-instruct
   ```

5. **Run**
   ```bash
   python main.py
   ```

## Architecture Overview

- **Agent Engine** (`agent_logic.py`): Orchestrates multi-turn reasoning with planning and reflection
- **RAG Pipeline** (`rag_logic.py`): Embeds and retrieves from knowledge base using FAISS
- **Tools** (`tools.py`): Knowledge search, web search, calculations
- **Knowledge Base** (`data/`): Domain-specific FinOps documentation
- **Models**: Microsoft Phi-4 Multimodal for unified text+image understanding

## Usage

```
You: What are the best practices for reducing cloud waste?
Image (chemin local, ou Entrée pour ignorer): [optional image path]
```

Query the agent with any FinOps-related question. Optionally attach images for visual cost analysis.
