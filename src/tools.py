"""Nutrition lookup tool — queries the USDA FoodData Central API."""
import re
import requests
import os
from dotenv import load_dotenv

load_dotenv()

USDA_API_KEY = os.getenv("USDA_API_KEY", "DEMO_KEY")  # Use your free key from fdc.nal.usda.gov/api-key-signup

UNIT_WORDS = {
    "lb", "lbs", "pound", "pounds",
    "oz", "ounce", "ounces",
    "cup", "cups",
    "tsp", "teaspoon", "teaspoons",
    "tbsp", "tablespoon", "tablespoons",
    "gram", "grams", "g", "kg",
    "ml", "l", "liter", "litre",
    "inch", "inches",
    "slice", "slices",
    "piece", "pieces",
    "can", "cans",
    "clove", "cloves",
    "stalk", "stalks",
    "stick", "sticks",
    "head", "heads",
    "bunch", "bunches",
    "package", "packages",
    "package",
    "pinch", "dash",
    "small", "medium", "large",
}

NOISE_WORDS = {
    "of", "to", "or", "for", "with", "a", "an", "the",
    "diced", "minced", "chopped", "sliced", "grated", "crushed", "shredded",
    "ground", "fresh", "dried", "frozen", "raw", "cooked", "boiled",
    "fine", "finely", "coarsely",
    "optional", "taste", "needed",
}


def clean_ingredient(ingredient: str) -> str:
    """Strip quantities, units, prep words to get a clean food name USDA can match."""
    s = ingredient.lower()
    # Remove anything in parentheses
    s = re.sub(r"\([^)]*\)", " ", s)
    # Remove numbers and fractions (1, 1/2, 1.5, 1-2, etc.)
    s = re.sub(r"\d+([\./-]\d+)?", " ", s)
    # Remove special characters except letters and spaces
    s = re.sub(r"[^\w\s]", " ", s)
    # Split into words and remove units & noise
    words = [w for w in s.split() if w not in UNIT_WORDS and w not in NOISE_WORDS]
    # Keep first 3 meaningful words (e.g. "chicken breast skinless")
    result = " ".join(words[:3]).strip()
    return result or ingredient


def _valid_per_100g(value: float) -> bool:
    """Per 100g sanity check: no nutrient should exceed 100g (or ~900 kcal)."""
    return 0 <= value <= 100


def get_nutrition(ingredient: str) -> str:
    """Get nutritional info per 100g for a food item, via USDA FoodData Central."""
    clean = clean_ingredient(ingredient)
    if not clean:
        return f"No nutrition info found for '{ingredient}'"
    try:
        url = "https://api.nal.usda.gov/fdc/v1/foods/search"
        params = {
            "query": clean,
            "pageSize": 1,
            "api_key": USDA_API_KEY,
            "dataType": ["Foundation", "SR Legacy"],  # most reliable per-100g data
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        if not data.get("foods"):
            return f"No nutrition info found for '{clean}'"

        food = data["foods"][0]
        name = food.get("description", clean)
        nutrients = food.get("foodNutrients", [])

        info = {"Calories": None, "Protein": None, "Carbs": None, "Fat": None}
        cal_value = None
        for n in nutrients:
            nname = n.get("nutrientName", "")
            value = n.get("value", 0)
            unit = n.get("unitName", "")
            if "Energy" in nname and "KCAL" in unit.upper():
                cal_value = value
                info["Calories"] = f"{value:.0f} kcal"
            elif "Protein" in nname and _valid_per_100g(value):
                info["Protein"] = f"{value:.1f} g"
            elif "Carbohydrate" in nname and _valid_per_100g(value):
                info["Carbs"] = f"{value:.1f} g"
            elif "Total lipid" in nname and _valid_per_100g(value):
                info["Fat"] = f"{value:.1f} g"

        # If everything is None, USDA didn't return usable per-100g data
        if not any(v for v in info.values()):
            return f"No nutrition info found for '{clean}'"
        # If calories are wildly off, treat as invalid
        if cal_value is not None and (cal_value > 900 or cal_value < 0):
            return f"No nutrition info found for '{clean}'"

        result = f"Nutrition for {name} (per 100g):\n"
        for key, val in info.items():
            result += f"  {key}: {val or 'N/A'}\n"
        return result
    except Exception as e:
        return f"Error fetching nutrition data: {str(e)}"


if __name__ == "__main__":
    # Test on real first-ingredient strings from the recipe dataset
    tests = [
        "1 lb chicken breast, diced",
        "2 cups all-purpose flour",
        "1/2 cup brown sugar",
        "olive oil",
        "3 cloves garlic minced",
        "tomatoes (diced)",
    ]
    for t in tests:
        print(f"INPUT: {t}")
        print(f"  CLEANED: {clean_ingredient(t)}")
        print(get_nutrition(t))
        print("---")