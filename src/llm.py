"""LLM wrapper for NutriBot — generates conversational responses using OpenAI."""
import os
from dotenv import load_dotenv

load_dotenv()

_client = None


def get_client():
    """Lazily create the OpenAI client."""
    global _client
    if _client is None:
        try:
            from openai import OpenAI
            key = os.getenv("OPENAI_API_KEY", "")
            if not key or key.startswith("sk-placeholder"):
                return None
            _client = OpenAI(api_key=key)
        except Exception:
            return None
    return _client


def generate_intro(user_query: str, recipes: list, preferences: list) -> str:
    """Write a short, friendly intro to the recipes we found."""
    if not recipes:
        return (
            "Hmm, I couldn't find anything matching that with your current filters. "
            "Try different ingredients or remove a dietary filter."
        )

    client = get_client()

    # Fallback if no API key / no credit
    if client is None:
        names = ", ".join(r["recipe"]["name"] for r in recipes[:3])
        return f"Here's what I found for you: {names}. The top match is shown in full below!"

    recipe_list = "\n".join(
        f"- {r['recipe']['name']} (key ingredients: {', '.join(r['recipe']['ingredients'][:5])})"
        for r in recipes
    )
    pref_text = ""
    if preferences:
        pref_text = f"\nThe user's dietary preferences: {', '.join(preferences)}."

    prompt = f"""You are NutriBot — a warm, conversational cooking assistant.

The user said: "{user_query}"{pref_text}

You found these recipes for them:
{recipe_list}

Write a short, friendly intro (2 sentences max) acknowledging what they want and pointing them at the recipes below. Be conversational, not formal. No markdown, no bullets, no bold. Just plain text."""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        names = ", ".join(r["recipe"]["name"] for r in recipes[:3])
        return f"Here's what I found for you: {names}. The top match is shown in full below!"


def answer_followup(user_query: str, recipe: dict, chat_history: list) -> str:
    """Answer a follow-up question about a recipe (substitutions, mods, etc.)."""
    client = get_client()
    if client is None:
        return (
            "I'd love to help with substitutions and modifications, but I need an OpenAI API "
            "key with credit to do that. Add one to your .env file and try again!"
        )

    history_text = "\n".join(
        f"{m['role']}: {m['content'][:150]}"
        for m in chat_history[-4:]
        if isinstance(m.get("content"), str)
    )
    prompt = f"""You are NutriBot. The user is asking a follow-up about this recipe:

Recipe: {recipe.get('name', 'unknown')}
Ingredients: {', '.join(recipe.get('ingredients', []))}

Recent conversation:
{history_text}

The user just asked: "{user_query}"

Answer helpfully and concisely (max 4 sentences). Plain text, no markdown."""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return "I had trouble answering that. Could you rephrase?"
