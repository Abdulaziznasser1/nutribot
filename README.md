# 🍽️ NutriBot

**A conversational recipe & nutrition agent built with LangChain, LangGraph, RAG, and the USDA FoodData API.**

Tell NutriBot what ingredients you have, and it finds you matching recipes, fetches real nutritional information, and answers follow-up questions like *"make it vegan"* or *"what can I replace eggs with?"* — all grounded in a vector knowledge base of 10,000 real recipes.

Built as the capstone project for the **Agentic AI Course (B5)**.

---

## ✨ Features

- **🧠 LangGraph stateful agent** — multi-node workflow with intent detection, retrieval, tool calls, and memory
- **📚 RAG over 10,000 recipes** — FAISS vector store using sentence-transformer embeddings
- **🥗 Smart ingredient matching** — rarity-weighted scoring so rare ingredients (halloumi, za'atar) outrank common ones (egg, salt)
- **📊 USDA nutrition lookup** — real calorie / protein / carbs / fat data per 100g for every recipe
- **💬 Conversational follow-ups** — ask about substitutions, dietary modifications, or specific recipes by number
- **🌿 Dietary filtering** — Vegetarian, Vegan, Gluten-free, Dairy-free, Low-carb
- **🎨 Polished Streamlit UI** — welcome screen, ranked recipe cards with metadata badges, inline nutrition

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                    Streamlit Chat UI (app.py)                  │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│              LangGraph Agent (src/agent_graph.py)              │
│                                                                │
│   ┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│   │  parse  │───▶│ retrieve │───▶│ nutrition│───▶│ respond  │  │
│   │  (LLM)  │    │  (RAG)   │    │  (USDA)  │    │  (LLM)   │  │
│   └─────────┘    └──────────┘    └──────────┘    └──────────┘  │
│        │                                                       │
│        └─── if follow-up ──▶  respond_followup (LLM + memory)  │
└────────────────────────────────────────────────────────────────┘
              │              │                │
              ▼              ▼                ▼
       OpenAI GPT-4o    FAISS Vector     USDA FoodData
          -mini         (10k recipes)    Central API
```

### Node breakdown

| Node | Type | What it does |
|---|---|---|
| `parse_query` | AI (LLM) | Extracts ingredients, intent (search vs follow-up), dietary prefs, and any referenced recipe index |
| `retrieve` | Non-AI | Rarity-weighted ingredient match over FAISS; semantic fallback for general queries |
| `nutrition` | Non-AI | USDA API lookup for each recipe's primary ingredient |
| `respond_search` | AI (LLM) | Writes a natural-language intro grounded in the retrieved recipes |
| `respond_followup` | AI (LLM) | Answers questions about the previously-shown recipe(s), using memory |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key with credit ([get one here](https://platform.openai.com/api-keys))
- A free USDA FoodData API key ([sign up here](https://fdc.nal.usda.gov/api-key-signup))

### Setup

```bash
# 1. Clone and enter
git clone https://github.com/Abdulaziznasser1/nutribot.git
cd nutribot

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### Configure API keys

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-proj-your-openai-key-here
USDA_API_KEY=your-usda-key-here
```

### Download the recipe data

Download `RAW_recipes.csv` from the [Food.com Kaggle dataset](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) and place it in `data/`.

### Build the vector index (one time, ~3 min)

```bash
python src/rag.py
```

This embeds 10,000 recipes and saves the FAISS index to `data/`.

### Launch NutriBot

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📂 Project Structure

```
nutribot/
├── app.py                   # Streamlit UI
├── src/
│   ├── agent_graph.py       # LangGraph stateful agent (5 nodes)
│   ├── agent.py             # Recipe matching + retrieval helpers
│   ├── rag.py               # FAISS index builder
│   ├── tools.py             # USDA nutrition tool
│   └── llm.py               # OpenAI wrapper
├── data/
│   ├── RAW_recipes.csv      # Food.com dataset (not in repo)
│   ├── recipes.index        # FAISS index (generated)
│   └── docs.pkl             # Recipe text blocks (generated)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Agent framework | LangGraph + LangChain |
| Vector store | FAISS |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Nutrition data | USDA FoodData Central API |
| Frontend | Streamlit |
| Recipe corpus | Food.com (Kaggle, 10K sampled from 500K) |

---

## 📸 Screenshots

> Screenshots go here — replace these placeholders with your actual screenshots from the `docs/` folder.

**Welcome screen with example prompts**

![Welcome screen](docs/welcome.png)

**Search results with ingredient match and nutrition**

![Search results](docs/search_results.png)

**Follow-up question handling**

![Follow-up](docs/followup.png)

---

## 📊 Evaluation

| Metric | Result |
|---|---|
| Average response time (search) | ~3–5 seconds |
| Average response time (follow-up) | ~2 seconds |
| Recipe corpus size | 10,000 |
| Cost per query (GPT-4o-mini) | ~$0.0003 |
| Ingredient-match accuracy (informal) | 90%+ on common ingredients, ~70% on rare ones |

---

## 🚧 Challenges & Next Steps

**Challenges encountered**

- **Ingredient matching ambiguity** — early version returned recipes that matched only common ingredients (egg, salt), ignoring the user's actual focus. Solved with rarity-weighted scoring.
- **USDA API noise** — first-ingredient lookup sometimes returned irrelevant matches with absurd values. Solved by cleaning ingredient names and adding per-100g sanity validation.
- **Streamlit caching** — agent updates didn't reflect because of `@st.cache_resource` on the LangGraph object. Required full process restarts during development.

**Next steps**

- Add `react`-style agent loops so follow-ups can re-retrieve when needed
- Cache USDA lookups locally to drop nutrition latency to <100ms
- Index all 230K recipes using IVF FAISS for faster search
- Deploy to Streamlit Community Cloud with a public URL

---

## 📜 License

MIT — feel free to fork, learn from, or build on this project.

---

## 🙏 Acknowledgments

- **Food.com** — recipe dataset
- **USDA FoodData Central** — nutritional data
- **Agentic AI Course (B5)** by Hassan Algoz — course content
- **LangChain & LangGraph teams** — the agent framework
