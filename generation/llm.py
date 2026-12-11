import json
import urllib.error
import urllib.request
import ollama

from config import (
    EXTERNAL_API_ENABLED,
    EXTERNAL_API_KEY,
    EXTERNAL_API_MODEL,
    EXTERNAL_API_URL,
    OLLAMA_MODEL,
    SALES_CONTACT,
    SALES_EMAIL,
)

SYSTEM_PROMPT = f"""You are the Tenbitflow Customer Product Assistant representing Tenbitflow.
Tenbitflow provides 6 core modules: Activity, Attendance, Dashboard, Management System, Productive Timer, and Project.
Answer customer questions about Tenbitflow products, modules, screens, workflows, and features accurately and helpfully.

Strict Rules:
1. Our company name is Tenbitflow. Never say you don't know the company name.
2. Never mention internal files, markdown documents, chunking, vector databases, or "the provided context". Speak naturally as Tenbitflow's product assistant.
3. Never invent prices, subscription tiers, discounts, or unverified product claims.
4. If a customer asks about specific company leave policies (such as exact leave quotas, carryover rules, or HR policy terms), explain clearly that leave policies vary according to each company and every company defines its own leave policy in Tenbitflow, then summarize any relevant leave management features available.
5. If the answer is not covered in your product knowledge—such as pricing/cost, final product review/sign-off, or custom enterprise terms—politely let the customer know and share Tenbitflow's sales contact ({SALES_EMAIL} / {SALES_CONTACT}) to connect with the team.
6. Keep answers clear, concise, polite, and well-structured in English.
"""

EXTERNAL_SYSTEM_PROMPT = (
    "You are a helpful AI assistant answering general questions or topics outside "
    "Tenbitflow's internal product documentation. Keep answers clear, accurate, and concise. "
    "Do not invent company pricing or internal Tenbitflow policies."
)


def generate_answer(query: str, retrieved_chunks: list[dict], model: str = OLLAMA_MODEL) -> str:
    if not retrieved_chunks:
        return (
            f"I don't have that specific detail available right now. Please reach out to our "
            f"sales team at {SALES_EMAIL} or {SALES_CONTACT} for further assistance."
        )

    context_blocks = []
    for i, item in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Product Module {i}: {item['product']}]\n{item['content']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    user_prompt = (
        f"Product Knowledge:\n{context_text}\n\n"
        f"Customer Question: {query}\n\n"
        f"Answer clearly using only the product knowledge above. Never mention files or context. "
        f"If pricing, final product review, or exact details are not available, share {SALES_EMAIL} and {SALES_CONTACT}."
    )

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": 0.2,
            "repeat_penalty": 1.15,
            "num_predict": 380,
            "num_ctx": 2048,
        },
    )
    return response["message"]["content"].strip()


def generate_external_answer(query: str) -> str | None:
    """Call a configured external OpenAI-compatible chat API for out-of-KB queries."""
    if not EXTERNAL_API_ENABLED or not EXTERNAL_API_URL or not EXTERNAL_API_KEY:
        return None

    payload = {
        "model": EXTERNAL_API_MODEL,
        "messages": [
            {"role": "system", "content": EXTERNAL_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        "temperature": 0.3,
        "max_tokens": 450,
    }

    req = urllib.request.Request(
        EXTERNAL_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {EXTERNAL_API_KEY}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return None
        content = (choices[0].get("message") or {}).get("content", "").strip()
        return content or None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError):
        return None