"""Builds the FAISS vector store used by NutriBot for recipe retrieval.

Run this once whenever you want to refresh the recipe corpus:
    python src/rag.py

It writes two files into data/:
    - recipes.index   (FAISS embeddings)
    - docs.pkl        (the recipe text blocks)
"""
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import ast

load_dotenv()

# How many recipes to load into the vector store.
# More = better coverage of unusual ingredients & cuisines.
# 10000 is a good balance: ~3x more variety than 3000, builds in ~3 minutes.
SAMPLE_SIZE = 10000


def load_recipes(path: str = "data/RAW_recipes.csv", sample: int = SAMPLE_SIZE):
    print(f"Loading recipes (sampling {sample:,} from the dataset)...")
    df = pd.read_csv(path)
    df = df[["name", "ingredients", "steps", "tags"]].dropna()
    # Drop recipes with too-few or too-many ingredients (likely dirty data)
    df = df[df["ingredients"].str.len().between(20, 2000)]
    if len(df) > sample:
        df = df.sample(n=sample, random_state=42)
    print(f"Loaded {len(df):,} recipes!")
    return df


def parse_ingredients(raw):
    try:
        return [i.lower().strip() for i in ast.literal_eval(raw)]
    except Exception:
        return [raw.lower().strip()]


def format_recipe(row) -> str:
    return (
        f"Recipe: {row['name']}\n"
        f"Ingredients: {row['ingredients']}\n"
        f"Steps: {row['steps']}\n"
        f"Tags: {row['tags']}"
    )


def build_documents(df) -> list:
    docs = [format_recipe(row) for _, row in df.iterrows()]
    return docs


def build_vector_store(docs):
    print(f"Embedding {len(docs):,} recipes — this is the slow step...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        docs,
        show_progress_bar=True,
        batch_size=64,            # bigger batches = faster on most machines
        convert_to_numpy=True,
    ).astype("float32")

    print("Building FAISS index...")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    print("Saving index + docs to disk...")
    faiss.write_index(index, "data/recipes.index")
    with open("data/docs.pkl", "wb") as f:
        pickle.dump(docs, f)
    print("✅ Vector store saved!")
    return index, docs, model


if __name__ == "__main__":
    df = load_recipes()
    docs = build_documents(df)
    build_vector_store(docs)
    print(f"\nDone! NutriBot now knows {len(docs):,} recipes.")