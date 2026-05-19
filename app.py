"""NutriBot — Streamlit UI driven by the LangGraph agent.

Matches the capstone proposal: LangChain + LangGraph + RAG + USDA + Memory.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import streamlit as st
from agent_graph import NutriBotAgent

st.set_page_config(
    page_title="NutriBot",
    page_icon="🍽️",
    layout="wide",
)

# ── Custom CSS ──
st.markdown("""
<style>
.stApp { background-color: #0f1117; }

/* Header */
.nutribot-title {
    text-align: center; font-size: 3.2rem; font-weight: 800;
    background: linear-gradient(135deg, #4CAF82, #2E8B57);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0; letter-spacing: -0.02em;
}
.nutribot-subtitle {
    text-align: center; color: #64748b; font-size: 1.05rem;
    margin-bottom: 2rem; font-weight: 400;
}

/* Welcome (empty state) */
.welcome-card {
    background: linear-gradient(135deg, #131922, #0d1318);
    border: 1px solid #1e2937;
    border-radius: 20px;
    padding: 2rem 2rem 1.5rem 2rem;
    margin: 1rem auto 2rem auto;
    max-width: 760px;
    text-align: center;
}
.welcome-emoji { font-size: 3rem; margin-bottom: 0.5rem; }
.welcome-title {
    font-size: 1.5rem; font-weight: 700; color: #e2e8f0;
    margin-bottom: 0.4rem;
}
.welcome-text {
    color: #94a3b8; font-size: 0.95rem; line-height: 1.55;
    max-width: 540px; margin: 0 auto 1.4rem auto;
}
.welcome-label {
    font-size: 0.72rem; font-weight: 600; color: #4CAF82;
    text-transform: uppercase; letter-spacing: 0.12em;
    margin-bottom: 0.8rem;
}

/* Override Streamlit's default button to look like a suggestion chip */
.stButton > button {
    background: linear-gradient(135deg, #1a2e1f, #1e3a28) !important;
    border: 1px solid #2c4a3a !important;
    color: #cbd5e1 !important;
    border-radius: 12px !important;
    padding: 0.6rem 1rem !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
    text-align: left !important;
    height: auto !important;
    white-space: normal !important;
    line-height: 1.4 !important;
}
.stButton > button:hover {
    border-color: #4CAF82 !important;
    background: linear-gradient(135deg, #1e3a28, #245539) !important;
    color: #4CAF82 !important;
    transform: translateY(-1px);
}
section[data-testid="stSidebar"] .stButton > button {
    background: #1a2535 !important;
    border: 1px solid #334155 !important;
    color: #cbd5e1 !important;
    text-align: center !important;
}

/* Intro text */
.intro-text {
    background: linear-gradient(135deg, #1a2535, #1a2030);
    border-left: 3px solid #4CAF82;
    padding: 14px 18px;
    border-radius: 0 14px 14px 0;
    color: #cbd5e1; font-size: 0.96rem;
    margin-bottom: 1rem; line-height: 1.55;
}

/* Recipe cards */
.recipe-card {
    background: linear-gradient(135deg, #1a2e1f, #1e3a28);
    border: 1px solid #2E8B57;
    border-radius: 18px;
    padding: 1.4rem;
    margin: 0.7rem 0;
    box-shadow: 0 4px 20px rgba(46, 139, 87, 0.08);
}
.recipe-card.secondary {
    background: linear-gradient(135deg, #161e1a, #181f1b);
    border: 1px solid #2c4a3a;
    padding: 1.1rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
}
.recipe-rank {
    display: inline-block; font-size: 0.7rem; font-weight: 700; color: #4CAF82;
    background: #0d1f13; padding: 4px 11px; border-radius: 10px;
    text-transform: uppercase; margin-bottom: 0.6rem; letter-spacing: 0.08em;
}
.recipe-title {
    font-size: 1.45rem; font-weight: 700; color: #4CAF82;
    margin-bottom: 0.6rem; letter-spacing: -0.01em;
}
.recipe-card.secondary .recipe-title { font-size: 1.1rem; }

/* Metadata badges (cuisine, time, diet, etc.) */
.meta-row { margin-bottom: 0.9rem; }
.meta-badge {
    display: inline-block;
    background: #0d1f13;
    border: 1px solid #2c5a3a;
    color: #86c5a3;
    padding: 3px 10px;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 2px 4px 2px 0;
}
.meta-badge.cuisine { border-color: #5a3a2c; color: #c5a386; background: #1f130d; }
.meta-badge.time    { border-color: #2c4a5a; color: #86a3c5; background: #0d131f; }
.meta-badge.diet    { border-color: #2c5a3a; color: #86c5a3; background: #0d1f13; }
.meta-badge.course  { border-color: #5a2c5a; color: #c586c5; background: #1f0d1f; }
.meta-badge.ease    { border-color: #5a5a2c; color: #c5c586; background: #1f1f0d; }

/* Section labels */
.section-label {
    font-size: 0.7rem; font-weight: 600; color: #2E8B57;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.45rem;
}

/* Ingredient chips */
.ingredient-chip {
    display: inline-block; background: #0d1f13; border: 1px solid #2E8B57;
    color: #4CAF82; padding: 4px 11px; border-radius: 20px;
    font-size: 0.82rem; margin: 3px;
}

/* Steps */
.step-item {
    background: #0d1f13; border-left: 3px solid #2E8B57;
    border-radius: 0 10px 10px 0; padding: 8px 13px; margin: 5px 0;
    color: #cbd5e1; font-size: 0.9rem; line-height: 1.5;
}

/* Tags */
.tag-chip {
    display: inline-block; background: #1a2535; color: #94a3b8;
    padding: 2px 9px; border-radius: 12px; font-size: 0.72rem; margin: 2px;
}

/* Nutrition */
.nutrition-card {
    background: linear-gradient(135deg, #1a1f2e, #161a26);
    border: 1px solid #334155;
    border-radius: 14px; padding: 1.1rem 1.5rem; margin-top: 1rem;
}
.nutrition-row {
    display: flex; justify-content: space-between; padding: 5px 0;
    border-bottom: 1px solid #1e293b; color: #94a3b8; font-size: 0.92rem;
}
.nutrition-row:last-child { border-bottom: none; }
.nutrition-value { color: #4CAF82; font-weight: 600; }

/* Match summary */
.match-card {
    background: linear-gradient(135deg, #1a2535, #1a2030);
    border: 1px solid #334155;
    border-radius: 14px; padding: 11px 15px; margin: 0.5rem 0 1rem 0;
}
.match-card.warn {
    background: linear-gradient(135deg, #2e1f0d, #261a0d);
    border-color: #92400e; color: #fbbf24;
}
.found-chip {
    display: inline-block; background: #0d1f13; border: 1px solid #2E8B57;
    color: #4CAF82; padding: 2px 9px; border-radius: 20px;
    font-size: 0.75rem; margin: 2px;
}
.missing-chip {
    display: inline-block; background: #2e0d0d; border: 1px solid #8B2E2E;
    color: #ef4444; padding: 2px 9px; border-radius: 20px;
    font-size: 0.75rem; margin: 2px;
}
.pref-chip {
    display: inline-block; background: #0d1f2e; border: 1px solid #2E5B8B;
    color: #60a5fa; padding: 2px 9px; border-radius: 20px;
    font-size: 0.75rem; margin: 2px;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #0a0d13; }
section[data-testid="stSidebar"] h2 { color: #4CAF82; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_agent():
    return NutriBotAgent()

bot = load_agent()


# ── Sidebar ──
with st.sidebar:
    st.markdown("## 🥗 Dietary Preferences")
    st.caption("NutriBot will filter recipes accordingly")

    if "preferences" not in st.session_state:
        st.session_state.preferences = []

    diet_options = ["Vegetarian", "Vegan", "Gluten-free", "Dairy-free", "Low-carb"]
    new_prefs = []
    for d in diet_options:
        if st.checkbox(d, value=(d in st.session_state.preferences), key=f"diet_{d}"):
            new_prefs.append(d)
    st.session_state.preferences = new_prefs

    st.markdown("---")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_recipe = {}
        st.session_state.last_recipes = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        "<div style='color:#64748b;font-size:0.8rem;line-height:1.6;'>"
        "<b style='color:#94a3b8;'>Tech stack</b><br/>"
        "LangChain + LangGraph<br/>"
        "FAISS RAG (10,000 recipes)"
        "USDA FoodData API<br/>"
        "GPT-4o-mini<br/><br/>"
        "<i>Agentic AI Capstone</i>"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Header ──
st.markdown('<p class="nutribot-title">🍽️ NutriBot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="nutribot-subtitle">Tell me what ingredients you have — I find recipes, '
    'fetch nutrition, and answer follow-ups.</p>',
    unsafe_allow_html=True,
)


# ── Chat state ──
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_recipe" not in st.session_state:
    st.session_state.last_recipe = {}
if "last_recipes" not in st.session_state:
    st.session_state.last_recipes = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ── Welcome screen (empty state) with clickable examples ──
EXAMPLE_PROMPTS = [
    "🍗 I have chicken, rice and tomatoes",
    "🌱 Quick vegan dinner ideas",
    "🥚 High-protein breakfast with eggs",
    "🍝 Easy pasta with mushrooms",
]

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-emoji">👋</div>
            <div class="welcome-title">Welcome to NutriBot</div>
            <div class="welcome-text">
                I'm a recipe & nutrition agent built with LangChain and LangGraph.
                List your ingredients, ask for a meal idea, or pick one below to start.
            </div>
            <div class="welcome-label">✨ Try one of these</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLE_PROMPTS))
    for col, example in zip(cols, EXAMPLE_PROMPTS):
        with col:
            if st.button(example, key=f"ex_{example}", use_container_width=True):
                # Strip the emoji prefix before sending
                clean = example.split(" ", 1)[1] if " " in example else example
                st.session_state.pending_prompt = clean
                st.rerun()


# ── Replay chat history ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(msg["content"], unsafe_allow_html=True)


# ── Metadata extraction ──
CUISINE_TAGS = {
    "italian": "🇮🇹 Italian", "mexican": "🇲🇽 Mexican", "american": "🇺🇸 American",
    "asian": "🥢 Asian", "indian": "🇮🇳 Indian", "french": "🇫🇷 French",
    "mediterranean": "🌊 Mediterranean", "chinese": "🥢 Chinese", "thai": "🇹🇭 Thai",
    "japanese": "🍣 Japanese", "greek": "🇬🇷 Greek", "spanish": "🇪🇸 Spanish",
    "middle-eastern": "🌙 Middle Eastern", "european": "🌍 European", "british": "🇬🇧 British",
    "southern-united-states": "🍑 Southern US", "tex-mex": "🌶️ Tex-Mex",
}
TIME_TAGS = {
    "15-minutes-or-less": "⏱️ 15 min", "30-minutes-or-less": "⏱️ 30 min",
    "60-minutes-or-less": "⏱️ 1 hour", "4-hours-or-less": "⏱️ 4 hours",
}
DIET_TAGS = {
    "vegetarian": "🌱 Vegetarian", "vegan": "🌿 Vegan", "low-carb": "🥑 Low-carb",
    "gluten-free": "🌾 Gluten-free", "dairy-free": "🥛 Dairy-free", "low-fat": "💪 Low-fat",
    "healthy": "💚 Healthy", "low-sodium": "🧂 Low-sodium", "low-cholesterol": "❤️ Low-chol",
    "low-calorie": "🔥 Low-cal",
}
COURSE_TAGS = {
    "main-dish": "🍽️ Main", "appetizers": "🥗 Starter", "desserts": "🍰 Dessert",
    "side-dishes": "🥦 Side", "breakfast": "🌅 Breakfast", "lunch": "🥪 Lunch",
    "snacks": "🍿 Snack", "soups-stews": "🍲 Soup", "salads": "🥗 Salad",
    "beverages": "🥤 Drink", "sandwiches": "🥪 Sandwich",
}
EASE_TAGS = {
    "easy": "✨ Easy", "beginner-cook": "👶 Beginner",
    "for-1-or-2": "👤 Small batch", "kid-friendly": "👨‍👩‍👧 Kid-friendly",
}


def build_metadata_badges(tags) -> str:
    """Pick at most ~6 colored badges from the recipe tags."""
    if not tags:
        return ""
    lower_tags = [str(t).lower().strip() for t in tags]

    badges = []
    for t in lower_tags:
        if t in CUISINE_TAGS:
            badges.append(("cuisine", CUISINE_TAGS[t]))
            break  # only one cuisine
    for t in lower_tags:
        if t in TIME_TAGS:
            badges.append(("time", TIME_TAGS[t]))
            break  # only the tightest time, but tags are unordered, so first wins
    for t in lower_tags:
        if t in COURSE_TAGS:
            badges.append(("course", COURSE_TAGS[t]))
            break
    for t in lower_tags:
        if t in EASE_TAGS:
            badges.append(("ease", EASE_TAGS[t]))
            break
    for t in lower_tags:
        if t in DIET_TAGS:
            badges.append(("diet", DIET_TAGS[t]))
    badges = badges[:6]

    if not badges:
        return ""
    html = "".join(
        f'<span class="meta-badge {kind}">{label}</span>'
        for kind, label in badges
    )
    return f'<div class="meta-row">{html}</div>'


MEDALS = ["🥇 Best Match", "🥈 Also Good", "🥉 Worth a Look"]


def render_nutrition_block(nutrition: str) -> str:
    """Render a nutrition block inside a recipe card. Returns empty string if invalid."""
    if not nutrition or "No nutrition info" in nutrition:
        return ""
    lines = [
        l for l in nutrition.split("\n")
        if ":" in l and "Nutrition for" not in l and "N/A" not in l
    ]
    if not lines:
        return ""
    try:
        vals = [float(l.split(":")[1].strip().split()[0]) for l in lines]
        if all(v == 0 for v in vals) or any(v > 900 for v in vals):
            return ""
    except (ValueError, IndexError):
        return ""
    rows = "".join(
        f'<div class="nutrition-row"><span>{l.split(":")[0].strip()}</span>'
        f'<span class="nutrition-value">{l.split(":")[1].strip()}</span></div>'
        for l in lines if l.strip()
    )
    return (
        f'<div class="nutrition-card" style="margin-top:0.8rem;">'
        f'<div class="section-label">📊 Nutrition (per 100g of first ingredient)</div>'
        f'{rows}</div>'
    )


def render_recipe_card(recipe_data: dict, rank: int) -> str:
    recipe = recipe_data["recipe"]
    matched = recipe_data.get("matched", [])
    nutrition = recipe_data.get("nutrition", "")
    secondary = " secondary" if rank > 1 else ""
    medal = MEDALS[rank - 1] if rank <= 3 else f"#{rank}"

    badges_html = build_metadata_badges(recipe.get("tags", []))
    nutrition_html = render_nutrition_block(nutrition)

    match_html = ""
    if matched:
        chips = "".join(f'<span class="found-chip">✓ {i}</span>' for i in matched)
        match_html = f'<div style="margin-bottom:0.6rem">{chips}</div>'

    ingredients_html = "".join(
        f'<span class="ingredient-chip">🥄 {str(ing).strip()}</span>'
        for ing in recipe.get("ingredients", [])
    )
    step_limit = 8 if rank == 1 else 6
    steps_html = "".join(
        f'<div class="step-item"><strong>{i+1}.</strong> {str(step).strip().capitalize()}</div>'
        for i, step in enumerate(recipe.get("steps", [])[:step_limit])
    )
    body = (
        f'{match_html}'
        f'{badges_html}'
        f'<div class="section-label">🥗 Ingredients</div>'
        f'<div style="margin-bottom:1rem">{ingredients_html}</div>'
        f'<div class="section-label">👨‍🍳 Steps</div>'
        f'<div>{steps_html}</div>'
    )

    return (
        f'<div class="recipe-card{secondary}">'
        f'<div class="recipe-rank">{medal}</div>'
        f'<div class="recipe-title">🍴 {recipe.get("name", "Recipe")}</div>'
        f'{body}'
        f'{nutrition_html}'
        f'</div>'
    )


def render_search_response(result: dict) -> str:
    recipes = result.get("recipes", [])
    not_matched = result.get("not_matched", [])
    intro = result.get("response_text", "")
    detected = result.get("detected_preferences", [])

    if not recipes:
        return f'<div class="intro-text">{intro}</div>'

    parts = [f'<div class="intro-text">{intro}</div>']

    if detected:
        chips = "".join(f'<span class="pref-chip">+ {p}</span>' for p in detected)
        parts.append(
            f'<div class="match-card">'
            f'<div class="section-label">🧠 New preferences detected</div>{chips}</div>'
        )

    if not_matched:
        chips = "".join(f'<span class="missing-chip">✗ {i}</span>' for i in not_matched)
        parts.append(
            f'<div class="match-card">'
            f'<div class="section-label">Couldn\'t find in any recipe</div>{chips}</div>'
        )

    for i, r in enumerate(recipes, 1):
        parts.append(render_recipe_card(r, i))

    if len(recipes) > 1:
        parts.append(
            '<div class="match-card" style="margin-top:0.8rem;">'
            '<div class="section-label">💡 Tip</div>'
            '<div style="color:#94a3b8;font-size:0.85rem;line-height:1.5;">'
            'Want to dig into a specific one? Just say <i>"make recipe 2 vegan"</i>, '
            '<i>"tell me about the third one"</i>, or <i>"can I replace the eggs in the second recipe?"</i>'
            '</div></div>'
        )

    return "".join(parts)


def render_followup_response(result: dict) -> str:
    return f'<div class="intro-text">{result.get("response_text", "")}</div>'


# ── Handle pending prompt from welcome screen buttons ──
prompt_from_buttons = st.session_state.pending_prompt
if prompt_from_buttons:
    st.session_state.pending_prompt = None

# ── Chat input ──
typed_prompt = st.chat_input("e.g. I have chicken, rice and tomatoes... or 'make it vegan'")

active_prompt = typed_prompt or prompt_from_buttons

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            chat_history = [
                {
                    "role": m["role"],
                    "content": m.get("plain", "") if m["role"] == "assistant" else m["content"],
                }
                for m in st.session_state.messages[:-1]
            ]

            result = bot.run(
                user_query=active_prompt,
                chat_history=chat_history,
                preferences=st.session_state.preferences,
                last_recipe=st.session_state.last_recipe,
                last_recipes=st.session_state.last_recipes,
            )

            if result.get("last_recipe"):
                st.session_state.last_recipe = result["last_recipe"]
            if result.get("last_recipes"):
                st.session_state.last_recipes = result["last_recipes"]

            if result.get("recipes"):
                response_html = render_search_response(result)
            else:
                response_html = render_followup_response(result)

        st.markdown(response_html, unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_html,
        "plain": result.get("response_text", ""),
    })

    # If the prompt came from a button, force a rerun to clear the welcome screen
    if prompt_from_buttons:
        st.rerun()