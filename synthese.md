# FinOps Cloud Advisor Agent: Architectural Synthesis

## System Overview

The FinOps Cloud Advisor Agent is a **multimodal, agentic RAG system** that combines:
1. **Phi-4-Multimodal LLM** (microsoft/phi-4-multimodal-instruct)
2. **Three-Phase Execution Orchestration** (Planning → ReAct → Reflection)
3. **Integrated Tool Suite** (Knowledge Base Search, Web Search, Calculator)

This architecture is explicitly grounded in four core concepts: **alignment**, **fusion strategies**, **latent representations**, and **conditioning**.

---

## Architectural Choice 1: Multimodal Alignment (TEXT + IMAGE + AUDIO)

### Design Decision
We adopted **Phi-4-Multimodal** as the core inference engine, which natively accepts text, image, and audio tokens in the same context window.

### Alignment Justification
**Alignment** refers to projecting different modalities into a shared latent representation space. Phi-4-Multimodal achieves this through:

- **Vision Encoder** (ViT-style): Projects image patches into a continuous embedding space
- **Audio Encoder** (Whisper-style): Projects spectrograms into the same shared latent space  
- **Text Tokenizer**: Maps words and subwords into the same space  
- **Unified Embedding Dimension**: All modalities converge to the same vector dimension

This alignment enables **cross-modal reasoning without external CLIP-style bridges**. When a user provides an image alongside text, the model doesn't require separate vision-language matching—the encoders directly produce aligned representations.

**Why This Matters for FinOps**:
- Cost dashboards (images) can be directly correlated with textual optimization recommendations
- No intermediate retrieval step is needed to "understand" a screenshot of cloud metrics
- The system can reason jointly over visual cost anomalies and textual policy constraints

---

## Architectural Choice 2: Early Fusion Strategy

### Design Decision
Image and audio embeddings are **concatenated directly with text tokens** in the input sequence, rather than encoded separately and combined at output.

### Fusion Strategy Justification
**Fusion strategies** determine *how* and *when* modalities are combined:

- **Early Fusion** (Our Choice): `[text_tokens | image_tokens | audio_tokens] → Transformer → Output`
  - All tokens compete for attention from the start
  - The transformer's self-attention can attend across ALL modalities simultaneously
  
- **Alternative: Late Fusion**: Each modality is encoded independently, then outputs are combined
  - Requires explicit fusion rules (concatenation, multiplication, gating, etc.)
  - Adds architectural complexity

**Why Early Fusion**:
1. **Single Attention Mechanism**: Leverages the transformer's built-in cross-modal attention
2. **No Information Loss**: Prevents bottlenecks of late-fusion methods
3. **Natural for Planning**: When decomposing a complex FinOps task (e.g., "reduce cloud spend"), the planner can see both cost graphs and organizational constraints in a unified representation

**Code Evidence** (agent_logic.py):
```python
# Image tokens are concatenated with text tokens directly in the same content list
{"type": "text", "text": "..."},
{"type": "image_url", "image_url": {"url": data_uri}}
# Both appear in messages sent to the Phi-4 model
```

---

## Architectural Choice 3: Image-to-Text Latent Bridge (Cross-Modal Projection)

### Design Decision
When an image is provided, `analyze_image()` calls the multimodal LLM to produce a **rich textual description** of the image, which is then injected into downstream phases.

### Latent Representations Justification
**Latent representations** are the compressed, abstract encodings the model learns. This design choice exploits them strategically:

1. **Image Latent Space**: The vision encoder compresses a cost dashboard PNG into a fixed-size tensor
2. **Text Latent Space**: The LLM's internal layers map that tensor semantically into natural language  
3. **Reusable Bridge**: That textual projection becomes a "latent representation checkpoint" usable by text-only components

**Why Create This Bridge**:
- The **RAG retriever** is text-based (iterates through markdown files)
- By externally converting `image → text`, we don't need to retrain or modify the retriever to handle images
- The textual description captures the *semantic content* of the image in the same space as our knowledge base documents

**Practical Benefit**: A FinOps dashboard screenshot (image) is automatically translated into semantically meaningful text that can be matched against our knowledge base. The image's latent visual features (patterns, colors, metrics) are projected through the model's text latent space into natural language that retrieval can understand.

---

## Architectural Choice 4: Image-Conditioned Planning, Reasoning, and Reflection

### Design Decision
The `image_context` (textual description) is threaded through all three execution phases:
- **Planning Phase**: Plans are conditioned on visual constraints
- **ReAct Phase**: Reasoning and actions are aware of the image
- **Reflection Phase**: Validation checks consistency with visual evidence

### Conditioning Justification
**Conditioning** is the process of using auxiliary information (images, prefixes, constraints) to influence generation. In generative models and diffusion, conditioning shapes output probabilities. Here we apply the same principle:

**1. Planning Conditioned on Image** (agent_logic.py, plan() method)
```python
planner_prompt = f"""
    Question: {query}
    {image_section}  # ← Image context conditions the planning
    Décompose-la en étapes...
"""
```
- The planner receives BOTH the user's query AND a semantic description of any provided image
- Plans are *conditioned* on visual evidence (e.g., "there's a cost spike in region X" from the screenshot)
- Result: The decomposed steps are more precise because they're grounded in visual facts

**2. ReAct Agent Conditioned on Image** (agent_logic.py, _run_react() method)
```python
enriched_step = f"{step}\n[Contexte visuel]: {image_context}" if image_context else step
answer = self._run_react(enriched_step, image_context=image_context)
```
- Tool invocations (knowledge_base_search, web_search, calculator) are influenced by visual context
- When the agent decides to search for "cost optimization strategies," it remembers it's solving a problem grounded in specific dashboard data
- Result: Tool calls are more targeted and contextually relevant

**3. Reflection Conditioned on Image** (agent_logic.py, reflect() method)
```python
reflection_prompt = f"""
    Question: {question}
    {image_section}  # ← Image context conditions the reflection
    Answer: {answer}
    Verify the answer aligns with the visual context...
"""
```
- The reflector validates that the answer is consistent with the image
- Prevents hallucinations that contradict actual visual evidence
- Result: High-confidence, multimodal-validated answers that respect both text and image constraints

---

## System Flow: Unified Architecture

```
User Input (text + optional image)
    │
    ├─→ [IMAGE ANALYSIS PHASE] ← Alignment + Latent Bridge
    │   encode_image() → data_uri
    │   analyze_image() → image_context (text semantic bridge)
    │   Returns: Rich textual description of image contents
    │
    ├─→ [PLANNING PHASE] ← Image-Conditioned Planning
    │   Input: query + image_context
    │   Early fusion: text and visual description in same prompt
    │   Output: steps = ["Step 1", "Step 2", ...]
    │
    ├─→ [ReAct PHASE] ← Image-Conditioned Reasoning & Tools
    │   For each step:
    │   ├─ Condition on query + image_context (visual grounding)
    │   ├─ Early fusion: both texts attend together in LLM
    │   ├─ Tool invocation (knowledge_base_search, web_search, calculator)
    │   └─ Observations refine subsequent reasoning
    │   Output: partial_answers
    │
    ├─→ [REFLECTION PHASE] ← Image-Conditioned Validation
    │   Input: original_question + image_context + combined_answer
    │   Reflection conditions on visual evidence
    │   Validates answer consistency with image
    │   Output: final_reflected_answer
    │
    └─→ User ← Final multimodal-grounded response
```

---

## Concept Integration Summary

| Concept | Implementation | Benefit for FinOps |
|---------|----------------|-------------------|
| **Alignment** | Phi-4 projects text, image, audio to shared latent dimensions | Unified reasoning over cost dashboards + policies without external bridges |
| **Fusion Strategy** | Early concatenation of [text \| image \| audio] tokens | Transformer's self-attention handles cross-modal dependencies; no bottleneck |
| **Latent Representations** | image → text bridge via multimodal LLM projection | RAG and planning access visual semantics through text latent space |
| **Conditioning** | image_context injected into planning, ReAct, reflection prompts | Plans, reasoning, and validation are grounded in actual visual evidence |

---

## Design Trade-offs & Justifications

### Why Early Fusion Over Late Fusion?
**Considered Alternative**: Encode image and text separately, then combine via gating/multiplication
- **Problem**: Loses early cross-attention between modalities; transformer can't jointly optimize text-image representations
- **Our Choice**: Early concatenation lets transformer self-attention naturally handle cross-modal correlations
- **Impact**: More efficient, more naturally aligned representations, better for joint planning

### Why Single Multimodal Model (Phi-4) Over Separate Models?
**Considered Alternative**: CLIP-based vision encoder + text-only LLM with separate fusion
- **Problem**: Requires external retrieval step; adds latency and architectural complexity
- **Our Choice**: Phi-4-Multimodal provides alignment in a single model  
- **Impact**: Simpler deployment, lower latency, unified latent space from training

### Why Image-to-Text Bridge Rather Than Multimodal RAG?
**Considered Alternative**: Build a custom RAG with multimodal embeddings (text + image vectors in FAISS)
- **Problem**: Requires retraining embeddings, complex index management, slower inference
- **Our Choice**: Project images to text semantically; use existing text-based RAG
- **Impact**: Pragmatic, maintainable, leverages existing infrastructure

---

## Key Architectural Insight

The entire system is built on a **cascade of latent representation projections**:

1. **Visual Latent** (image pixels) → 
2. **Aligned Latent** (shared Phi-4 space) → 
3. **Semantic Text Latent** (natural language) → 
4. **Knowledge Base Latent** (stored documents) →
5. **Reasoned Output Latent** (agent inference)

Each phase conditions the next, ensuring that visual information propagates through planning, reasoning, and validation without loss of semantic content.

---

## Conclusion

This architecture is **intentionally multimodal, deliberately aligned, strategically fused, and consciously conditioned**. Every choice—from Phi-4's unified latent space to the image-to-text bridge to the three-phase orchestration—directly serves FinOps cost optimization by enabling:

✓ **Joint reasoning** over images (cost dashboards) and text (optimization policies)  
✓ **Precise planning** that accounts for visual constraints and metrics  
✓ **Grounded tool invocations** that relate to actual cloud cost data  
✓ **Validated answers** that respect multimodal evidence (image + text alignment)  

The architecture is a coherent application of modern multimodal LLM principles to the specific domain of cloud financial optimization.

---

## Tests

![alt text](image-1.png)
![alt text](image.png)
