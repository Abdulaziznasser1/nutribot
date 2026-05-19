"""NutriBot agent — finds top 3 recipes by ingredient match, filtered by diet."""
import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tools import get_nutrition
import ast

load_dotenv()


# Dietary preference filters — recipes containing any of these words get excluded
EXCLUDE_INGREDIENTS = {
    "Vegetarian": [
        "chicken", "beef", "pork", "fish", "shrimp", "bacon",
        "turkey", "ham", "sausage", "lamb", "salmon", "tuna", "anchovy",
    ],
    "Vegan": [
        "chicken", "beef", "pork", "fish", "shrimp", "bacon",
        "turkey", "ham", "sausage", "lamb", "salmon", "tuna", "anchovy",
        "milk", "cheese", "butter", "cream", "yogurt", "egg", "honey",
    ],
    "Gluten-free": [
        "wheat", "flour", "bread", "pasta", "noodle", "soy sauce", "barley", "rye", "couscous",
    ],
    "Dairy-free": [
        "milk", "cheese", "butter", "cream", "yogurt", "sour cream", "whipped",
    ],
    "Low-carb": [
        "rice", "pasta", "potato", "bread", "sugar", "flour", "noodle",
    ],
}


def load_vector_store():
    index = faiss.read_index("data/recipes.index")
    with open("data/docs.pkl", "rb") as f:
        docs = pickle.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, docs, model


def extract_ingredients_from_query(query: str) -> list:
    stop_words = {
        "i", "have", "want", "make", "with", "and", "or", "a",
        "the", "can", "what", "me", "some", "any", "got", "using",
        "use", "something", "recipe", "cook", "food", "meal", "dish",
        "only", "just", "for", "to", "my", "your", "please",
    }
    words = query.lower().replace(",", " ").split()
    return [w for w in words if w not in stop_words and len(w) > 2]


def passes_dietary_filter(doc: str, preferences: list) -> bool:
    """True if the recipe satisfies all selected dietary filters."""
    if not preferences:
        return True
    doc_lower = doc.lower()
    for pref in preferences:
        for bad in EXCLUDE_INGREDIENTS.get(pref, []):
            if bad in doc_lower:
                return False
    return True


def find_top_recipes(user_ingredients: list, docs: list, preferences: list = None, top_n: int = 3):
    """Return up to top_n recipes scored by rarity-weighted ingredient match."""
    if not user_ingredients:
        return []

    candidate_docs = [d for d in docs if passes_dietary_filter(d, preferences or [])]
    if not candidate_docs:
        return []

    # Compute rarity weights against the full corpus
    total = len(docs)
    weights = {}
    for ing in user_ingredients:
        count = sum(1 for d in docs if ing in d.lower())
        weights[ing] = total / max(count, 1)

    scored = []
    for doc in candidate_docs:
        doc_lower = doc.lower()
        matched = [ing for ing in user_ingredients if ing in doc_lower]
        score = sum(weights[ing] for ing in matched)
        if score > 0:
            scored.append({"score": score, "doc": doc, "matched": matched})

    scored.sort(reverse=True, key=lambda x: x["score"])
    return scored[:top_n]


def parse_recipe(raw: str) -> dict:
    lines = raw.strip().split("\n")
    recipe = {}
    for line in lines:
        if line.startswith("Recipe:"):
            recipe["name"] = line.replace("Recipe:", "").strip().title()
        elif line.startswith("Ingredients:"):
            try:
                recipe["ingredients"] = ast.literal_eval(line.replace("Ingredients:", "").strip())
            except Exception:
                recipe["ingredients"] = []
        elif line.startswith("Steps:"):
            try:
                recipe["steps"] = ast.literal_eval(line.replace("Steps:", "").strip())
            except Exception:
                recipe["steps"] = []
        elif line.startswith("Tags:"):
            try:
                recipe["tags"] = ast.literal_eval(line.replace("Tags:", "").strip())[:5]
            except Exception:
                recipe["tags"] = []
    return recipe


def run_agent(user_query: str, index, docs, model, preferences: list = None) -> dict:
    """Main entrypoint. Returns top 3 recipes + nutrition for the top one."""
    user_ingredients = extract_ingredients_from_query(user_query)

    # Try exact-ingredient matching first (with dietary filter)
    top = find_top_recipes(user_ingredients, docs, preferences, top_n=3)

    # Fallback to semantic search if nothing matched
    used_fallback = False
    if not top:
        used_fallback = True
        query_vec = model.encode([user_query]).astype("float32")
        _, indices = index.search(query_vec, 10)
        candidates = [docs[i] for i in indices[0]]
        candidates = [d for d in candidates if passes_dietary_filter(d, preferences or [])]
        if not candidates:
            return {
                "recipes": [],
                "query": user_query,
                "preferences": preferences or [],
                "used_fallback": True,
                "not_matched": user_ingredients,
            }
        top = [{"doc": d, "matched": [], "score": 0} for d in candidates[:3]]

    # Build the recipes list
    recipes = []
    for item in top:
        recipe = parse_recipe(item["doc"])
        recipes.append({
            "recipe": recipe,
            "matched": item["matched"],
            "score": item["score"],
        })

    # Nutrition info for the top recipe only
    if recipes and recipes[0]["recipe"].get("ingredients"):
        first_ing = str(recipes[0]["recipe"]["ingredients"][0]).strip().strip("'\"")
        recipes[0]["nutrition"] = get_nutrition(first_ing)

    # Track ingredients that nothing matched
    not_matched = []
    if user_ingredients:
        all_matched = set()
        for r in recipes:
            all_matched.update(r["matched"])
        not_matched = [ing for ing in user_ingredients if ing not in all_matched]

    return {
        "recipes": recipes,
        "query": user_query,
        "preferences": preferences or [],
        "used_fallback": used_fallback,
        "not_matched": not_matched,
    }


if __name__ == "__main__":
    print("Loading NutriBot...")
    index, docs, model = load_vector_store()
    print("Ready!\n")
    print("Test 1: halloumi cheese and egg (vegetarian)")
    result = run_agent("halloumi cheese and egg", index, docs, model, preferences=["Vegetarian"])
    print(f"  Used fallback: {result['used_fallback']}, Not matched: {result['not_matched']}")
    for i, r in enumerate(result["recipes"], 1):
        print(f"  {i}. {r['recipe']['name']}  (matched: {r['matched']}, score: {r['score']:.1f})")