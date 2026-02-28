import os
import base64
import requests
from dotenv import load_dotenv
from tools import knowledge_base_search, web_search, calculator

# minimal helper for building multimodal LLM messages; using simple dicts

def nvidia_chat(messages, model=None, temperature=0.30, max_tokens=8192, top_p=0.70, stream=False):
    """Call the NVIDIA /chat/completions endpoint with the provided messages.

    `messages` should be a list of dicts.  The caller is responsible for
    constructing any multimodal content blocks (e.g. image_url entries).
    """
    if model is None:
        model = NVIDIA_MODEL
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    # sanitize messages: truncate any very long text segments to avoid 400 errors
    safe_messages = []
    for m in messages:
        mcopy = m.copy()
        c = mcopy.get("content")
        if isinstance(c, str) and len(c) > 15000:
            mcopy["content"] = c[:15000] + "\n...[truncated]"
        elif isinstance(c, list):
            newlist = []
            for item in c:
                if isinstance(item, dict) and item.get("type") == "text":
                    txt = item.get("text", "")
                    if len(txt) > 15000:
                        it = item.copy()
                        it["text"] = txt[:15000] + "\n...[truncated]"
                        newlist.append(it)
                        continue
                newlist.append(item)
            mcopy["content"] = newlist
        safe_messages.append(mcopy)
    messages = safe_messages
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "stream": stream,
    }
    try:
        resp = requests.post(NVIDIA_BASE_URL, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as http_err:
        # log payload for debugging; truncate if extremely long
        ptxt = str(payload)
        if len(ptxt) > 1000:
            ptxt = ptxt[:1000] + "...<truncated>"
        print(f"nvidia_chat HTTPError {http_err}, payload start: {ptxt}")
        raise
    except Exception as e:
        print(f"nvidia_chat unexpected error: {e}")
        raise


# ---------------------------------------------------------------------------
# Multimodal Architecture Notes
# ---------------------------------------------------------------------------
# We use microsoft/phi-4-multimodal-instruct — NVIDIA's hosted multimodal LLM
# that accepts TEXT, IMAGE, and AUDIO tokens in the same context window.
#
# Architectural concepts at play:
#
#  1. ALIGNMENT: phi-4-multimodal projects visual patches and audio frames
#     into the same latent space as text tokens using modality-specific
#     encoders (vision encoder ~ViT, audio encoder ~Whisper-style).  This
#     shared representation is what makes cross-modal reasoning possible
#     without any external CLIP-style retrieval step.
#
#  2. EARLY FUSION: Image/audio tokens are concatenated with text tokens
#     directly in the input sequence.  The transformer's self-attention then
#     attends across ALL modalities simultaneously, as opposed to late-fusion
#     approaches that separately encode each modality and combine the outputs.
#
#  3. CONDITIONING: When an image is provided, its patch embeddings act as
#     soft prefix tokens that condition every subsequent text generation step.
#     This is identical in spirit to text conditioning in diffusion models,
#     but in the reverse direction: visual context shapes language output.
#
#  4. CROSS-MODAL RETRIEVAL: The agent first calls analyze_image() which asks
#     the multimodal LLM to produce a rich textual description of the image.
#     That description is then injected into the planner and ReAct prompts,
#     allowing the RAG retriever (which is text-based) to benefit from visual
#     information through the language bottleneck.
# ---------------------------------------------------------------------------

# Load environment variables from .env file
load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError(
        "NVIDIA_API_KEY not found. Create a .env file with: NVIDIA_API_KEY=nvapi-YOUR_KEY_HERE"
    )
# the HTTP helper and ChatOpenAI expect the full completions endpoint
# including the "/chat/completions" suffix.  earlier we used only /v1,
# which resulted in 404 errors because the library didn't append the path.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
# phi-4-multimodal-instruct: supports text + image + audio in the same prompt
NVIDIA_MODEL = "microsoft/phi-4-multimodal-instruct"

class AgenticRAG:
    def __init__(self, model_name=NVIDIA_MODEL, stream: bool = False):
        self.stream = stream
        self.model_name = model_name
        # keep tools list for manual ReAct execution
        self.tools = {"knowledge_base_search": knowledge_base_search,
                      "web_search": web_search,
                      "calculator": calculator}
        # prompt template pieces for manual ReAct reasoning
        self.react_system = (
            "You are an expert Conseiller financier Cloud intelligent. "
            "Your goal is to help optimize Cloud costs (especially GCP) using the FinOps Foundation framework.\n"
            "If you need external information or computation, you may call one of the following tools by issuing:\n"
            "Action: <tool_name>\nAction Input: <input>\n"
            "After receiving an observation you can continue reasoning.\n"
            "When you know the final answer, output:\n"
            "Final Answer: <your answer in FRENCH>\n"
        )

    def _run_react(self, query: str, image_context: str = "") -> str:
        """Perform a simple ReAct loop using the multimodal LLM and our tools."""
        scratch = ""
        # incorporate image context as additional user content
        if image_context:
            query = f"{query}\n[Contexte visuel]: {image_context}"
        while True:
            messages = [
                {"role": "system", "content": self.react_system},
                {"role": "user", "content": query + "\n" + scratch},
            ]
            resp = nvidia_chat(messages, model=self.model_name, stream=self.stream)
            output = resp["choices"][0]["message"]["content"]
            # check for tool action
            if "Action:" in output:
                # parse last action block
                lines = output.splitlines()
                action = None
                action_input = None
                for line in lines:
                    if line.startswith("Action:"):
                        action = line.split(":", 1)[1].strip()
                    elif line.startswith("Action Input:"):
                        action_input = line.split(":", 1)[1].strip()
                if action and action_input and action in self.tools:
                    try:
                        obs = self.tools[action](action_input)
                    except Exception as e:
                        obs = f"Erreur lors de l'appel de {action}: {e}"
                    scratch += f"\n{output}\nObservation: {obs}\n"
                    continue
            # if final answer present, return it
            if "Final Answer:" in output:
                return output.split("Final Answer:", 1)[1].strip()
            # otherwise treat full output as answer
            return output

    # -----------------------------------------------------------------------
    # Multimodal helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def encode_image(image_path: str) -> str:
        """Return a data-URI string for a local image file (JPEG or PNG).

        The phi-4-multimodal model accepts images inline in the message payload
        as a base64-encoded data URL, identical to the OpenAI vision API format:
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64,<b64>"}}

        This mirrors the raw NVIDIA request pattern:
            payload["messages"][0]["content"] = [
                {"type": "text",      "text": "..."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]
        """
        ext = os.path.splitext(image_path)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    def analyze_image(self, image_path: str, text_query: str = "") -> str:
        """Send image + text to the multimodal LLM and return its textual analysis.

        This implementation uses nvidia_chat directly rather than any
        langchain helper classes.
        """
        data_uri = self.encode_image(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {
                        "type": "text",
                        "text": (
                            text_query
                            or (
                                "Tu es un expert FinOps. Analyse cette image et décris "
                                "précisément ce qu'elle contient: graphiques de coûts, "
                                "ressources cloud, métriques, tableaux de bord, etc. "
                                "Sois aussi précis et détaillé que possible en français."
                            )
                        ),
                    },
                ],
            }
        ]
        # retry on server errors to be robust against occasional 500s
        import time
        last_exc = None
        for attempt in range(3):
            try:
                resp = nvidia_chat(messages, model=self.model_name, stream=self.stream)
                break
            except Exception as e:
                last_exc = e
                msg = str(e)
                print(f"image analysis attempt {attempt+1} error: {msg}")
                if "500" in msg or "Connection" in msg:
                    time.sleep(1 + attempt)
                    continue
                raise
        else:
            print(f"image analysis failed after retries: {last_exc}")
            raise last_exc
        return resp["choices"][0]["message"]["content"]

    def plan(self, query: str, image_context: str = "") -> list:
        """Planner: Décompose une requête complexe en étapes simples.

        When image_context is provided (output of analyze_image), it is
        injected into the planning prompt so the planner can reason about
        visual information alongside the text query — conditioning the plan
        on the image's latent representation (via its textual projection).
        Transient DEGRADED-function or 4xx errors are retried automatically.
        """
        image_section = (
            f"\nContexte visuel (issu de l'analyse d'image par le modèle multimodal):\n{image_context}\n"
            if image_context
            else ""
        )
        planner_prompt = f"""
        En tant qu'expert FinOps, analyse la question suivante : {query}
        {image_section}
        Décompose-la en 1 à 3 étapes de recherche ou de calcul si elle est complexe.
        Si la question est simple, répète-la comme une seule étape.
        Réponds uniquement avec les étapes, une par ligne, commençant par -
        """
        # retry loop for transient degradations
        import time
        last_exc = None
        for attempt in range(3):
            try:
                resp = nvidia_chat([
                    {"role": "user", "content": planner_prompt}
                ], model=self.model_name, stream=self.stream)
                break
            except Exception as e:
                last_exc = e
                msg = str(e)
                print(f"planner attempt {attempt+1} error: {msg}")
                if any(token in msg for token in ("DEGRADED function", "400", "404")):
                    time.sleep(2)
                    continue
                raise
        else:
            msg = str(last_exc) if last_exc else "unknown"
            if "DEGRADED function" in msg:
                print("planner degraded after retries, using direct query as single step")
                return [query]
            raise RuntimeError(f"planner unavailable after several attempts; last error: {last_exc}")

        output = resp["choices"][0]["message"]["content"]
        steps = [s.strip("- ") for s in output.split("\n") if s.strip()]
        return steps

    def reflect(self, question: str, answer: str, image_context: str = "") -> str:
        """Reflection: Revérifie la réponse pour s'assurer qu'elle suit les principes FinOps.

        When image_context is provided the reflection prompt also validates
        that the final answer correctly incorporates the visual evidence —
        this is image-conditioned generation quality assessment.
        """
        image_section = (
            f"\nContexte visuel analysé par le modèle multimodal:\n{image_context}\n"
            if image_context
            else ""
        )
        reflection_prompt = f"""
        Tu es un réviseur critique expert en FinOps.
        Question Originale : {question}
        {image_section}
        Réponse de l'Agent : {answer}
        
        Évalue cette réponse. Est-elle précise, complète et basée sur le framework FinOps ?
        Si un contexte visuel est fourni, vérifie aussi que la réponse en tient compte.
        Si elle est correcte, dis 'La réponse est robuste.' suivi de la réponse originale.
        Si elle manque de précision ou de calculs, fournis une version améliorée et plus "FinOps".
        """
        import time
        for attempt in range(3):
            try:
                resp = nvidia_chat([
                    {"role": "user", "content": reflection_prompt}
                ], model=self.model_name, stream=self.stream)
                break
            except Exception as e:
                msg = str(e)
                if "DEGRADED function" in msg or "400" in msg:
                    time.sleep(2)
                    continue
                raise
        else:
            raise RuntimeError("reflection call unavailable after several attempts")
        return resp["choices"][0]["message"]["content"]

    def execute_with_planning_and_reflection(self, query: str, image_path: str = None):
        """Main entry point.  Optionally accepts a local image path.

        When image_path is given:
          1. The image is encoded and sent to the multimodal LLM (phi-4)
             which returns a rich textual description (cross-modal bridge).
          2. That description is injected into the planner prompt
             (image-conditioned planning).
          3. The same description is appended to each ReAct agent step so
             the retrieval and reasoning phases are aware of the visual context.
          4. The reflection phase receives the image description as well,
             enabling image-conditioned response validation.
        """
        import time
        image_context = ""
        if image_path:
            print(f"\n--- Multimodal Image Analysis Phase ---")
            try:
                image_context = self.analyze_image(image_path)
                print(f"Image analysis:\n{image_context}\n")
            except Exception as e:
                print(f"Image analysis error (continuing without it): {e}")

        print(f"\n--- Planning Phase ---")
        try:
            steps = self.plan(query, image_context=image_context)
        except Exception as e:
            raise RuntimeError(f"planning failed: {e}")

        print(f"Steps planned: {steps}")
        
        partial_answers = []
        for step in steps:
            enriched_step = (
                f"{step}\n[Contexte visuel]: {image_context}" if image_context else step
            )
            print(f"\n--- Executing Step: {step} ---")
            time.sleep(1)

            # call the manual ReAct loop with retries
            for attempt in range(3):
                try:
                    answer = self._run_react(enriched_step, image_context=image_context)
                    partial_answers.append(answer)
                    break
                except Exception as e:
                    msg = str(e)
                    print(f"agent step error (attempt {attempt+1}): {msg}")
                    if "DEGRADED function" in msg or "400" in msg:
                        time.sleep(2)
                        continue
                    break
            else:
                print(f"step '{step}' failed after retries")
        combined_answer = "\n".join(partial_answers)
        
        print(f"\n--- Reflection Phase ---")
        time.sleep(1)
        # Pass image_context to reflection so the validator can verify the
        # answer against what was actually shown in the image.
        final_reflected_answer = self.reflect(query, combined_answer, image_context=image_context)
        return final_reflected_answer

if __name__ == "__main__":
    agent = AgenticRAG()
    user_query = "What is RAG and can you calculate the square root of 256 for me?"
    result = agent.execute_with_planning_and_reflection(user_query)
    print(f"\n--- FINAL ANSWER ---\n{result}")

