"""
knowledge.py — Baza wiedzy firmy (RAG)
======================================
Dokumenty polityki firmy zaindeksowane w ChromaDB.

Odpal samodzielnie żeby przetestować wyszukiwanie:
    python knowledge.py
"""

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from config import embeddings

# ── Baza wiedzy firmy ────────────────────────────────────────────────────────
knowledge_docs = [
    Document(
        page_content="""POLITYKA KATEGORYZACJI KOSZTÓW — wersja 2024
        Kategoria IT: faktury za oprogramowanie, licencje, subskrypcje SaaS,
        usługi chmurowe (AWS, Azure, GCP), sprzęt komputerowy, wsparcie techniczne.
        Limit akceptacji bez dodatkowej zgody: 10 000 PLN.
        Powyżej limitu wymagana akceptacja CTO.""",
        metadata={"kategoria": "IT"}
    ),
    Document(
        page_content="""POLITYKA KATEGORYZACJI KOSZTÓW — wersja 2024
        Kategoria Marketing: faktury za reklamy, kampanie digital, agencje reklamowe,
        eventy, materiały promocyjne, SEO/SEM, social media.
        Limit akceptacji bez dodatkowej zgody: 15 000 PLN.
        Powyżej limitu wymagana akceptacja CMO.""",
        metadata={"kategoria": "Marketing"}
    ),
    Document(
        page_content="""POLITYKA KATEGORYZACJI KOSZTÓW — wersja 2024
        Kategoria Consulting: faktury za usługi doradcze, audyty, szkolenia,
        outsourcing procesów, ekspertyzy prawne i finansowe.
        Limit akceptacji bez dodatkowej zgody: 20 000 PLN.
        Powyżej limitu wymagana akceptacja CFO.""",
        metadata={"kategoria": "Consulting"}
    ),
    Document(
        page_content="""PROCEDURA FLAGOWANIA — anomalie i podejrzane faktury
        Flaga WYSOKA_WARTOSC: kwota powyżej limitu kategorii.
        Flaga DUPLIKAT: ten sam dostawca i kwota w ciągu 30 dni.
        Flaga NIEZIDENTYFIKOWANY_DOSTAWCA: dostawca nie figuruje w rejestrze.
        Flaga NIEKOMPLETNE_DANE: brak NIP, adresu lub numeru faktury.
        Każda flaga wymaga ręcznej weryfikacji przed płatnością.""",
        metadata={"kategoria": "procedury"}
    ),
]

vectorstore = Chroma.from_documents(
    documents=knowledge_docs,
    embedding=embeddings,
    collection_name="polityka_firmy"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
print("✅ Baza wiedzy zaindeksowana\n")

# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "licencja Azure chmura",
        "kampania reklamowa Google Ads",
        "usługi doradcze audyt",
    ]
    for q in test_queries:
        print(f"🔍 Query: \"{q}\"")
        docs = retriever.invoke(q)
        for i, d in enumerate(docs):
            snippet = d.page_content.strip().replace('\n', ' ')[:100]
            print(f"   dok.{i+1} [{d.metadata.get('kategoria','?')}]: {snippet}...")
        print()
    print("✅ Knowledge base OK — retriever działa.")
