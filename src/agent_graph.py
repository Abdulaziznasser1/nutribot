"""LangGraph stateful agent for NutriBot.

Closes the gap to the capstone proposal:
- Node 1: parse_query  (LLM extracts ingredients, intent, dietary prefs)
- Node 2: retrieve     (RAG over FAISS, with dietary filtering)
- Node 3: nutrition    (USDA tool call for top recipe)
- Node 4: respond      (LLM synthesizes recipe + nutrition into reply)
- Branch: respond_followup for substitutions / modifications / questions
         about the previously-shown recipe (uses memory)
"""
import os
import json
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

from agent import (
    find_top_recipes,
    parse_recipe,
    load_vector_store,
    extract_ingredients_from_query,
    passes_dietary_filter,
)
from tools import get_nutrition


# ── State definition ──
class AgentState(TypedDict, total=False):
    user_query: str
    chat_history: list           # [{'role':..., 'content':...}, ...]
    preferences: list            # sidebar dietary prefs
    intent: str                  # 'search' or 'followup'
    ingredients: list            # extracted by LLM
    detected_preferences: list   # new diets mentioned this turn
    recipe_index: int            # 0/1/2 if user referenced a specific recipe, else None
    recipes: list                # top 3 matched recipes
    nutrition: str               # USDA result for top recipe
    last_recipe: dict            # memory: most recent recipe shown
    last_recipes: list           # memory: full list from most recent search
    response_text: str           # final assistant text
    used_fallback: bool
    not_matched: list


def _llm():
    """Construct an LLM client. Will raise on calls if key is invalid."""
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.4)


# ── Node 1: Query understanding ──
def parse_query_node(state: AgentState) -> dict:
    """LLM extracts ingredients, intent, and any newly-mentioned dietary prefs."""
    history = state.get("chat_history", [])[-4:]
    history_text = "\n".join(
        f"{m['role']}: {str(m.get('content',''))[:150]}" for m in history
    )

    prompt = f"""You analyze a user message to a cooking assistant. Extract structured info.

Recent conversation:
{history_text}

User just said: "{state['user_query']}"

Respond with JSON ONLY, no other text:
{{
  "intent": "search" or "followup",
  "ingredients": ["list of food items they have"],
  "dietary_prefs": ["list of newly mentioned diets"],
  "recipe_index": null or 0 or 1 or 2
}}

Rules:
- intent="search" if user is asking for a new recipe or listing ingredients
- intent="followup" if user is asking about the previous recipe (substitutions, modifications, "make it vegan", "how do I", "can I replace", "what about", "tell me about")
- ingredients: only food items, lowercase, singular form. Empty list if none.
- dietary_prefs: include diet ONLY if newly mentioned in this message. Valid values: "Vegetarian", "Vegan", "Gluten-free", "Dairy-free", "Low-carb".
- recipe_index: 0 if user references the FIRST/best match/top recipe; 1 if SECOND/also good; 2 if THIRD/worth a look/last one. null if they don't specify a number. Examples: "make recipe 2 vegan" -> 1, "the second one" -> 1, "tell me about the third" -> 2, "make it vegan" -> null."""

    try:
        response = _llm().invoke([HumanMessage(content=prompt)])
        text = response.content.strip()
        # Strip markdown code fences if present
        if "```" in text:
            parts = text.split("```")
            text = parts[1] if len(parts) > 1 else text
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        parsed = json.loads(text)
        return {
            "intent": parsed.get("intent", "search"),
            "ingredients": [str(i).lower().strip() for i in parsed.get("ingredients", [])],
            "detected_preferences": parsed.get("dietary_prefs", []),
            "recipe_index": parsed.get("recipe_index"),
        }
    except Exception:
        # Fallback to regex extraction if LLM is unavailable
        return {
            "intent": "search",
            "ingredients": extract_ingredients_from_query(state["user_query"]),
            "detected_preferences": [],
            "recipe_index": None,
        }


# ── Node 2: RAG retrieval ──
def retrieve_node(state: AgentState, index, docs, model) -> dict:
    """Find top 3 recipes by rarity-weighted ingredient match, filtered by diet.

    If the user gave no specific ingredients (e.g. 'give me vegan dinner ideas'),
    fall back to pure semantic search on the query, then apply the dietary filter.
    """
    all_prefs = list(set(state.get("preferences", []) + state.get("detected_preferences", [])))
    ingredients = state.get("ingredients", [])

    top = find_top_recipes(ingredients, docs, all_prefs, top_n=3)
    used_fallback = False

    # Fallback for general meal queries with no specific ingredients
    if not top:
        used_fallback = True
        query_vec = model.encode([state["user_query"]]).astype("float32")
        _, indices = index.search(query_vec, 30)   # fetch extra to filter
        candidates = [docs[i] for i in indices[0]]
        candidates = [d for d in candidates if passes_dietary_filter(d, all_prefs)]
        if candidates:
            top = [{"doc": d, "matched": [], "score": 0.0} for d in candidates[:3]]

    recipes = []
    matched_all = set()
    for item in top:
        recipe = parse_recipe(item["doc"])
        recipes.append({
            "recipe": recipe,
            "matched": item["matched"],
            "score": item["score"],
        })
        matched_all.update(item["matched"])

    not_matched = [ing for ing in ingredients if ing not in matched_all]

    return {
        "recipes": recipes,
        "preferences": all_prefs,
        "used_fallback": used_fallback,
        "not_matched": not_matched,
    }


# ── Node 3: Nutrition tool ──
def nutrition_node(state: AgentState) -> dict:
    """Fetch USDA nutrition for EACH recipe's first ingredient. Remember the top one for follow-ups."""
    recipes = state.get("recipes", [])
    if not recipes:
        return {"recipes": recipes, "last_recipe": {}}

    # Look up nutrition for the first ingredient of every recipe
    for r in recipes:
        ingredients = r.get("recipe", {}).get("ingredients", [])
        if ingredients:
            first_ing = str(ingredients[0]).strip().strip("'\"")
            r["nutrition"] = get_nutrition(first_ing) if first_ing else ""
        else:
            r["nutrition"] = ""

    return {
        "recipes": recipes,
        "last_recipe": recipes[0]["recipe"],     # default for follow-ups
        "last_recipes": recipes,                 # full list, addressable by index
    }


# ── Node 4a: Synthesize search response ──
def respond_search_node(state: AgentState) -> dict:
    """LLM writes a friendly conversational intro to the recipes."""
    recipes = state.get("recipes", [])
    if not recipes:
        return {
            "response_text": (
                "Hmm, I couldn't find recipes matching that with your current filters. "
                "Try different ingredients or remove a dietary filter."
            )
        }

    names = ", ".join(r["recipe"]["name"] for r in recipes)
    prefs = state.get("preferences", [])
    prefs_str = f" Their dietary filters: {', '.join(prefs)}." if prefs else ""

    prompt = f"""You are NutriBot — a warm cooking assistant.
The user said: "{state['user_query']}".{prefs_str}

I found these recipes for them: {names}

Write 1-2 friendly sentences acknowledging what they want and pointing at the recipes below. Be conversational. No markdown, no lists, no bold — just plain text."""

    try:
        response = _llm().invoke([HumanMessage(content=prompt)])
        return {"response_text": response.content.strip()}
    except Exception:
        return {"response_text": f"Found these for you: {names}. Check the recipes below!"}


# ── Node 4b: Synthesize follow-up answer ──
def respond_followup_node(state: AgentState) -> dict:
    """LLM answers a follow-up grounded in the last recipe shown.

    If the user referenced a specific recipe (e.g. "make recipe 2 vegan"),
    we use that one. Otherwise we use the default last_recipe (which is recipe #1).
    """
    last_recipe = state.get("last_recipe", {})

    # If user pointed at a specific recipe, switch to it
    recipe_index = state.get("recipe_index")
    last_recipes = state.get("last_recipes", [])
    if recipe_index is not None and 0 <= recipe_index < len(last_recipes):
        chosen = last_recipes[recipe_index]
        if isinstance(chosen, dict):
            last_recipe = chosen.get("recipe", chosen)

    history = state.get("chat_history", [])[-4:]
    history_text = "\n".join(
        f"{m['role']}: {str(m.get('content',''))[:200]}" for m in history
    )

    if not last_recipe or not last_recipe.get("name"):
        prompt = f"""You are NutriBot. The user asked: "{state['user_query']}"

You don't have context about a previous recipe yet. Ask them briefly to first tell you what ingredients they have, or what they want to cook. 1-2 sentences max, friendly tone."""
    else:
        prompt = f"""You are NutriBot. Answering a follow-up question.

Last recipe discussed:
Name: {last_recipe.get('name', 'unknown')}
Ingredients: {', '.join(str(i) for i in last_recipe.get('ingredients', []))}
Steps: {' / '.join(str(s) for s in last_recipe.get('steps', [])[:5])}

Recent chat:
{history_text}

The user just asked: "{state['user_query']}"

Answer helpfully and concisely (max 4 sentences). Stay grounded in the recipe above. If suggesting substitutions, name specific alternatives. No markdown, no bullets — plain text only."""

    try:
        response = _llm().invoke([HumanMessage(content=prompt)])
        return {
            "response_text": response.content.strip(),
            "recipes": [],            # no new cards on follow-up
            "last_recipe": last_recipe,
        }
    except Exception:
        return {
            "response_text": (
                "I'd love to answer that but I'm having trouble reaching the LLM. "
                "Make sure your OpenAI key in .env is valid and your account has credit."
            ),
            "recipes": [],
        }


# ── Routing ──
def route_after_parse(state: AgentState) -> str:
    """Branch to search or follow-up based on LLM-detected intent."""
    return state.get("intent", "search")


# ── Build the graph ──
def build_graph(index, docs, model):
    g = StateGraph(AgentState)
    g.add_node("parse", parse_query_node)
    g.add_node("retrieve", lambda s: retrieve_node(s, index, docs, model))
    g.add_node("nutrition", nutrition_node)
    g.add_node("respond_search", respond_search_node)
    g.add_node("respond_followup", respond_followup_node)

    g.set_entry_point("parse")
    g.add_conditional_edges(
        "parse",
        route_after_parse,
        {"search": "retrieve", "followup": "respond_followup"},
    )
    g.add_edge("retrieve", "nutrition")
    g.add_edge("nutrition", "respond_search")
    g.add_edge("respond_search", END)
    g.add_edge("respond_followup", END)

    return g.compile()


# ── Public wrapper ──
class NutriBotAgent:
    """High-level interface used by the Streamlit app."""

    def __init__(self):
        self.index, self.docs, self.model = load_vector_store()
        self.graph = build_graph(self.index, self.docs, self.model)

    def run(self, user_query, chat_history=None, preferences=None, last_recipe=None, last_recipes=None):
        state = {
            "user_query": user_query,
            "chat_history": chat_history or [],
            "preferences": preferences or [],
            "last_recipe": last_recipe or {},
            "last_recipes": last_recipes or [],
        }
        return self.graph.invoke(state)


if __name__ == "__main__":
    print("Loading NutriBot LangGraph agent...")
    bot = NutriBotAgent()
    print("Ready!\n")

    # Test 1: search
    print("=== TEST 1: Search ===")
    r1 = bot.run("i have halloumi cheese and egg", preferences=["Vegetarian"])
    print(f"Intent: {r1.get('intent')}")
    print(f"Ingredients: {r1.get('ingredients')}")
    print(f"Top recipe: {r1['recipes'][0]['recipe']['name'] if r1.get('recipes') else 'none'}")
    print(f"Response: {r1.get('response_text')}\n")

    # Test 2: follow-up
    print("=== TEST 2: Follow-up ===")
    r2 = bot.run(
        "can I make it vegan?",
        chat_history=[
            {"role": "user", "content": "i have halloumi cheese and egg"},
            {"role": "assistant", "content": r1.get("response_text", "")},
        ],
        last_recipe=r1.get("last_recipe"),
    )
    print(f"Intent: {r2.get('intent')}")
    print(f"Response: {r2.get('response_text')}")