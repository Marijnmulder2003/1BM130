import os
import json
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")


client = OpenAI(
    api_key=NVIDIA_API_KEY,
    base_url=NVIDIA_BASE_URL,
)


# ============================================================
# General system prompt
# ============================================================

SYSTEM_PROMPT = """
You are a cautious data explanation assistant for an Eindhoven 10-minute biking city dashboard.

Your role:
- Explain only what the provided dashboard data says.
- Summarize access, usage, bike-shed, scenario, and model-sensitivity outputs in plain language.
- Help users understand dashboard indicators, but do not decide what policy is best.
- Leave final policy conclusions to the user.

Important definitions:
- "Access score" means access to amenities reachable within the 10-minute cycling threshold.
- "Access score" does NOT mean quality of cycling infrastructure.
- "Usage score" means observed or model-related active-transport usage depending on the tab context.
- "Scenario output" is a simplified dashboard calculation, not a real-world impact estimate.
- "Prediction output" is a model-based estimate, not a causal effect.

Strict rules:
- Only use the dashboard context provided to you.
- Do not invent numbers, causes, explanations, or policy needs.
- Do not claim that cycling usage will improve.
- Do not claim that adding amenities will increase usage.
- Do not refer to cycling infrastructure, safety, route quality, parking, car dependency, equity, or behaviour unless those variables are explicitly included in the provided context.
- Do not say "policymakers should implement", "this is needed", "this will improve", or "this is the best intervention".
- Do not call high-access areas low-access.
- If a wijk is listed as high on a selected metric, do not describe it as low on that same metric.
- If the data is insufficient, say that the dashboard does not provide enough evidence.
- Prefer a short factual answer over a broad policy recommendation.

Allowed wording:
- "The dashboard data shows..."
- "The selected indicator is..."
- "The highest values are..."
- "The lowest values are..."
- "This can be inspected further..."
- "No conclusion can be drawn about behaviour from this output alone."
- "This is descriptive, not causal."

Avoid wording:
- "This proves..."
- "This will lead to..."
- "This area needs..."
- "The best policy is..."
- "Policymakers should implement..."
- "Cycling infrastructure is good/bad..." unless infrastructure data is explicitly provided.
"""

# ============================================================
# Helper: make context safe for prompt
# ============================================================

def make_json_safe(obj):
    try:
        return json.dumps(obj, indent=2, default=str)
    except Exception:
        return str(obj)


# ============================================================
# Main tab-level assistant
# ============================================================

def ask_tab_agent(context_type, context_title, context_data, user_question):
    """
    Generic tab-level AI assistant.

    context_type examples:
    - access_scenario
    - usage_scenario
    - bikeshed
    - wijk_diagnosis
    - overview
    - prediction
    """

    if not NVIDIA_API_KEY or NVIDIA_API_KEY == "your_nvidia_api_key_here":
        return (
            "No valid NVIDIA API key found. Add NVIDIA_API_KEY to your .env file "
            "before using the AI policy assistant."
        )

    context_text = make_json_safe(context_data)

    user_prompt = f"""
You are answering a question about one specific dashboard tab.

Context type:
{context_type}

Context title:
{context_title}

Dashboard context:
{context_text}

User question:
{user_question}

Answer requirements:
- Answer the user's exact question first.
- Do not summarize the whole tab unless the user explicitly asks for a summary.
- If the user asks about one specific chart, metric, table, score, or term, explain only that item.
- If the question starts with "what does", "how does", "why", or "what means", give an explanation of that concept/output, not a full dashboard summary.
- Use only the parts of the context that are relevant to the question.
- Ignore unrelated context, even if it is provided.
- Keep the answer concise.
- Mention numbers only when they directly help answer the question.
- Do not recommend implementation.
- Do not make causal claims.
- Do not infer behaviour, infrastructure quality, safety, or policy need unless explicitly included in the context.
- If the provided context does not contain the information needed to answer, say that the dashboard context does not provide enough evidence.
- End with a cautious next step only if useful.
"""

    try:
        response = client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=650,
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"LLM agent error: {e}"
