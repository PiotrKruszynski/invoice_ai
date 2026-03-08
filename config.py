"""
config.py — Konfiguracja LLM, embeddings i logowanie
=====================================================
Wspólna konfiguracja dla wszystkich modułów pipeline'u.

Odpal samodzielnie żeby sprawdzić czy LLM i embeddings działają:
    python config.py
"""

import os
import time
from dotenv import load_dotenv

load_dotenv()

# ── Verbose logging ─────────────────────────────────────────────────────────
VERBOSE = os.environ.get("VERBOSE", "1") == "1"


def log(label: str, text: str, indent: int = 3, color: str = "36"):
    """Wypisz log z kolorowym labelm (36=cyan, 33=yellow, 32=green, 35=magenta)."""
    if not VERBOSE:
        return
    prefix = " " * indent
    print(f"{prefix}\033[{color}m[{label}]\033[0m {text}")


def log_prompt(prompt: str, agent_name: str):
    if not VERBOSE:
        return
    print(f"   \033[33m[PROMPT -> {agent_name}]\033[0m")
    for line in prompt.strip().splitlines():
        print(f"   \033[2m|  {line}\033[0m")


def log_response(raw: str, agent_name: str):
    if not VERBOSE:
        return
    print(f"   \033[32m[RESPONSE <- {agent_name}]\033[0m")
    for line in raw.strip().splitlines():
        print(f"   \033[2m|  {line}\033[0m")


# ── Sprawdź klucz ────────────────────────────────────────────────────────────
if not os.environ.get("GROQ_API_KEY"):
    raise SystemExit("❌  Ustaw GROQ_API_KEY przed uruchomieniem!\n"
                     "    export GROQ_API_KEY='gsk_...'")

from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── LLM + Embeddings ─────────────────────────────────────────────────────────
print("⏳ Ładuję LLM i embeddings...")

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

print("✅ LLM i embeddings gotowe\n")

# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Test LLM — wysyłam 'Powiedz cześć'...")
    from langchain_core.messages import HumanMessage
    t0 = time.time()
    resp = llm.invoke([HumanMessage(content="Powiedz cześć po polsku, jednym zdaniem.")])
    print(f"  Odpowiedź ({time.time()-t0:.2f}s): {resp.content}")
    print("\n✅ Config OK — LLM i embeddings działają.")
