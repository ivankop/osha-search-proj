"""OpenAI client shared by the endpoints, plus the bill-summary embedding search (no longer wired to a route)."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads .env into environment variables

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "bill_sum_data.csv"
EMBEDDINGS_CACHE = PROJECT_ROOT / "bill_sum_data_embedded.pkl"

CHAT_MODEL = "gpt-6-luna-1"
EMBEDDING_MODEL = "text-embedding-ada-002"  # deployment name

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://vanpn-7464-resource.services.ai.azure.com/openai/v1",
)


def normalize_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()  # collapse all whitespace, incl. newlines
    s = re.sub(r"\. ,", "", s)
    s = s.replace("..", ".")
    s = s.replace(". .", ".")
    return s.strip()


def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> list[float]:
    return client.embeddings.create(input=[text], model=model).data[0].embedding


def create_embedded_df() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df_bills = df[["text", "summary", "title"]].copy()
    df_bills["text"] = df_bills["text"].apply(normalize_text)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    df_bills["n_tokens"] = df_bills["text"].apply(lambda x: len(tokenizer.encode(x)))
    df_bills = df_bills[df_bills.n_tokens < 8192].copy()
    df_bills["ada_v2"] = df_bills["text"].apply(get_embedding)
    return df_bills


def load_embedded_df() -> pd.DataFrame:
    """Load cached embeddings, or compute them once and cache to disk."""
    if EMBEDDINGS_CACHE.exists():
        return pd.read_pickle(EMBEDDINGS_CACHE)
    df = create_embedded_df()
    df.to_pickle(EMBEDDINGS_CACHE)
    return df


def cosine_similarity(a, b) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search_docs(df: pd.DataFrame, user_query: str, top_n: int = 4) -> pd.DataFrame:
    embedding = get_embedding(user_query)
    df = df.copy()
    df["similarities"] = df["ada_v2"].apply(lambda x: cosine_similarity(x, embedding))
    return df.sort_values("similarities", ascending=False).head(top_n)
