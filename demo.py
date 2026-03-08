"""
Multi-Agent Pipeline — Demo
============================
Odpal w Claude Code lub terminalu:

    pip install langchain langgraph langchain-groq chromadb \
                pypdf langchain-community tiktoken sentence-transformers
    
    export GROQ_API_KEY="gsk_TWÓJ_KLUCZ"   # https://console.groq.com
    python multi_agent_demo.py
"""

import os
import json
import time
from dotenv import load_dotenv

load_dotenv()

# ── Verbose logging ─────────────────────────────────────────────────────────
VERBOSE = os.environ.get("VERBOSE", "1") == "1"   # domyślnie włączone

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
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── LLM + Embeddings ─────────────────────────────────────────────────────────
print("⏳ Ładuję LLM i embeddings...")

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

print("✅ LLM i embeddings gotowe\n")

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

# ── Faktury testowe ──────────────────────────────────────────────────────────
INVOICES = [
    {
        "id": "FV/2024/001",
        "dostawca": "Microsoft Sp. z o.o.",
        "nip": "527-020-07-46",
        "opis": "Licencja Microsoft Azure — subskrypcja miesięczna, usługi chmurowe",
        "kwota": 8500.0,
        "waluta": "PLN",
        "data": "2024-11-15",
        "scenariusz": "✅ happy_path",
    },
    {
        "id": "FV/2024/002",
        "dostawca": "AgencjaReklam24",
        "nip": "123-456-78-90",
        "opis": "Kampania Google Ads + Facebook Ads — październik 2024",
        "kwota": 22000.0,
        "waluta": "PLN",
        "data": "2024-11-01",
        "scenariusz": "⚠️  wysoka_wartosc",
    },
    {
        "id": "FV/2024/003",
        "dostawca": "XYZ Consulting",
        "nip": None,
        "opis": "Usługi doradcze w zakresie transformacji cyfrowej",
        "kwota": 12000.0,
        "waluta": "PLN",
        "data": "2024-11-20",
        "scenariusz": "🔴 niekompletne_dane",
    },
    {
        "id": "FV/2024/004",
        "dostawca": "Tajemnicza Firma Sp. z o.o.",
        "nip": "999-999-99-99",
        "opis": "Usługi specjalne",
        "kwota": 45000.0,
        "waluta": "PLN",
        "data": "2024-11-22",
        "scenariusz": "🔴 podejrzana",
    },
]


# ── Helpers ──────────────────────────────────────────────────────────────────
def parse_json(text: str) -> dict:
    text = text.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except Exception as e:
        return {"error": str(e), "raw": text}


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── Agenty ───────────────────────────────────────────────────────────────────
def document_agent(invoice: dict) -> dict:
    print("\n🔷 DOCUMENT AGENT")
    log("INPUT", f"Faktura: {invoice.get('id')} | {invoice.get('dostawca')} | {invoice.get('kwota')} PLN", color="35")
    prompt = f"""Jesteś Document Agentem. Przeanalizuj dane faktury i zwróć JSON z polami:
invoice_id, vendor, nip, description, amount, currency, date, completeness_issues (lista).

Dane faktury:
{json.dumps(invoice, ensure_ascii=False, indent=2)}

Odpowiedz TYLKO poprawnym JSON."""
    log_prompt(prompt, "Document Agent")
    log("LLM", "Wysyłam request do Groq (Llama 3.3 70B)...", color="33")
    t0 = time.time()
    raw = llm.invoke([HumanMessage(content=prompt)]).content
    elapsed = time.time() - t0
    log("LLM", f"Odpowiedź w {elapsed:.2f}s ({len(raw)} znaków)", color="32")
    log_response(raw, "Document Agent")
    result = parse_json(raw)
    print(f"   Dostawca : {result.get('vendor')}")
    print(f"   Kwota    : {result.get('amount')} {result.get('currency')}")
    if result.get("completeness_issues"):
        print(f"   ⚠️  Problemy: {result['completeness_issues']}")
    return result


def rag_agent(parsed: dict, use_retrieval: bool = True) -> dict:
    label = "RAG AGENT" if use_retrieval else "RAG AGENT  ❌ (bez bazy wiedzy)"
    print(f"\n🔷 {label}")
    context = ""
    if use_retrieval:
        query = f"{parsed.get('description', '')} {parsed.get('vendor', '')}"
        log("RETRIEVER", f"Query: \"{query}\"", color="35")
        t0 = time.time()
        docs = retriever.invoke(query)
        elapsed = time.time() - t0
        context = "\n\n".join(d.page_content for d in docs)
        log("RETRIEVER", f"Znaleziono {len(docs)} dok. w {elapsed:.3f}s", color="32")
        for i, d in enumerate(docs):
            snippet = d.page_content.strip().replace('\n', ' ')[:120]
            log("RETRIEVER", f"  dok.{i+1} [{d.metadata.get('kategoria','?')}]: {snippet}...", color="36")
    else:
        print("   ⚠️  Retriever wyłączony — agent działa na ślepo!")
        log("RETRIEVER", "WYŁĄCZONY — brak kontekstu w prompcie!", color="31")

    prompt = f"""Jesteś RAG Agentem. Określ kategorię faktury i obowiązujące limity.
Odpowiedz jako JSON: category, limit_pln, approver_if_exceeded, confidence.

POLITYKA FIRMY:
{context if context else "(brak — baza wiedzy niedostępna)"}

FAKTURA:
Dostawca: {parsed.get('vendor')}
Opis: {parsed.get('description')}
Kwota: {parsed.get('amount')} {parsed.get('currency')}

Odpowiedz TYLKO poprawnym JSON."""
    log_prompt(prompt, "RAG Agent")
    log("LLM", "Wysyłam request do Groq (Llama 3.3 70B)...", color="33")
    t0 = time.time()
    raw = llm.invoke([HumanMessage(content=prompt)]).content
    elapsed = time.time() - t0
    log("LLM", f"Odpowiedź w {elapsed:.2f}s ({len(raw)} znaków)", color="32")
    log_response(raw, "RAG Agent")
    result = parse_json(raw)
    print(f"   Kategoria : {result.get('category')}")
    print(f"   Limit     : {result.get('limit_pln')} PLN")
    print(f"   Pewność   : {result.get('confidence')}")
    return result


def decision_agent(parsed: dict, policy: dict) -> dict:
    print("\n🔷 DECISION AGENT")
    log("INPUT", f"Dane z Document Agent: vendor={parsed.get('vendor')}, amount={parsed.get('amount')}", color="35")
    log("INPUT", f"Dane z RAG Agent: category={policy.get('category')}, limit={policy.get('limit_pln')}", color="35")
    prompt = f"""Jesteś Decision Agentem. Zwróć JSON z polami:
decision (ZATWIERDZ|ESKALUJ|ODRZUC), flags (lista z: WYSOKA_WARTOSC,
NIEZIDENTYFIKOWANY_DOSTAWCA, NIEKOMPLETNE_DANE, PODEJRZANY_OPIS),
required_approver, reasoning (1-2 zdania), risk_level (NISKIE|SREDNIE|WYSOKIE).

FAKTURA: {json.dumps(parsed, ensure_ascii=False)}
POLITYKA: {json.dumps(policy, ensure_ascii=False)}

Odpowiedz TYLKO poprawnym JSON."""
    log_prompt(prompt, "Decision Agent")
    log("LLM", "Wysyłam request do Groq (Llama 3.3 70B)...", color="33")
    t0 = time.time()
    raw = llm.invoke([HumanMessage(content=prompt)]).content
    elapsed = time.time() - t0
    log("LLM", f"Odpowiedź w {elapsed:.2f}s ({len(raw)} znaków)", color="32")
    log_response(raw, "Decision Agent")
    result = parse_json(raw)
    icons = {"ZATWIERDZ": "✅", "ESKALUJ": "⚠️ ", "ODRZUC": "❌"}
    print(f"   {icons.get(result.get('decision',''), '❓')} Decyzja  : {result.get('decision')}")
    print(f"   Ryzyko   : {result.get('risk_level')}")
    print(f"   Flagi    : {result.get('flags', [])}")
    print(f"   Powód    : {result.get('reasoning')}")
    return result


def reporter_agent(parsed: dict, policy: dict, decision: dict) -> dict:
    print("\n🔷 REPORTER AGENT")
    log("INPUT", f"Decyzja: {decision.get('decision')} | Ryzyko: {decision.get('risk_level')} | Flagi: {decision.get('flags', [])}", color="35")
    prompt = f"""Jesteś Reporter Agentem. Stwórz raport dla działu finansów.
Zwróć JSON: summary (2-3 zdania dla managera), next_steps (lista kroków).

Faktura: {json.dumps(parsed, ensure_ascii=False)}
Polityka: {json.dumps(policy, ensure_ascii=False)}
Decyzja: {json.dumps(decision, ensure_ascii=False)}

Odpowiedz TYLKO poprawnym JSON."""
    log_prompt(prompt, "Reporter Agent")
    log("LLM", "Wysyłam request do Groq (Llama 3.3 70B)...", color="33")
    t0 = time.time()
    raw = llm.invoke([HumanMessage(content=prompt)]).content
    elapsed = time.time() - t0
    log("LLM", f"Odpowiedź w {elapsed:.2f}s ({len(raw)} znaków)", color="32")
    log_response(raw, "Reporter Agent")
    result = parse_json(raw)
    print(f"\n   📋 Podsumowanie:\n   {result.get('summary')}")
    print(f"\n   📌 Następne kroki:")
    for i, step in enumerate(result.get("next_steps", []), 1):
        print(f"      {i}. {step}")
    return result


# ── Orchestrator ─────────────────────────────────────────────────────────────
def run_pipeline(invoice: dict, use_rag: bool = True) -> dict:
    section(f"PIPELINE: {invoice['id']}  {invoice['scenariusz']}")
    t_start = time.time()
    parsed   = document_agent(invoice)
    policy   = rag_agent(parsed, use_retrieval=use_rag)
    decision = decision_agent(parsed, policy)
    report   = reporter_agent(parsed, policy, decision)
    t_total  = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  ✅ KONIEC: {invoice['id']}  ({t_total:.1f}s, 4 wywołania LLM)")
    print(f"{'='*60}")
    return {"parsed": parsed, "policy": policy, "decision": decision, "report": report}


# ════════════════════════════════════════════════════════════════════════════
#  URUCHOMIENIE
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "█"*60)
print("  DEMO 1 — Happy Path (Azure, poniżej limitu)")
print("█"*60)
r1 = run_pipeline(INVOICES[0])

print("\n" + "█"*60)
print("  DEMO 2 — Eskalacja (marketing, powyżej limitu)")
print("█"*60)
r2 = run_pipeline(INVOICES[1])

print("\n" + "█"*60)
print("  DEMO 3 — Failure Mode: brak NIP")
print("█"*60)
r3 = run_pipeline(INVOICES[2])

print("\n" + "█"*60)
print("  DEMO 4 — Failure Mode: RAG wyłączony (halucynacja!)")
print("█"*60)
print("\n--- Z RAG ---")
p = document_agent(INVOICES[0])
with_rag    = rag_agent(p, use_retrieval=True)
print("\n--- BEZ RAG ---")
without_rag = rag_agent(p, use_retrieval=False)
print("\n💡 Porównanie:")
print(f"   Z RAG    → kategoria: {with_rag.get('category')}, limit: {with_rag.get('limit_pln')} PLN, approver: {with_rag.get('approver_if_exceeded')}")
print(f"   Bez RAG  → kategoria: {without_rag.get('category')}, limit: {without_rag.get('limit_pln')} PLN, approver: {without_rag.get('approver_if_exceeded')}")
print("   ⚠️  Agent bez RAG odpowiada PEWNIE, ale nie zna polityki Twojej firmy!")

print("\n" + "█"*60)
print("  DEMO 5 — Podejrzana faktura (niejasny opis, wysoka kwota)")
print("█"*60)
r5 = run_pipeline(INVOICES[3])

# ── Batch summary ─────────────────────────────────────────────────────────────
print("\n\n" + "="*70)
print("  📊 PODSUMOWANIE BATCH")
print("="*70)
print(f"\n{'ID':<15} {'Dostawca':<26} {'Kwota':>10}  {'Decyzja':<12} {'Ryzyko':<10} Flagi")
print("-"*85)
for inv, res in zip(INVOICES, [r1, r2, r3, r5]):
    dec  = res["decision"].get("decision", "?")
    icon = {"ZATWIERDZ": "✅", "ESKALUJ": "⚠️ ", "ODRZUC": "❌"}.get(dec, "❓")
    flags = ", ".join(res["decision"].get("flags", [])) or "—"
    print(f"{inv['id']:<15} {inv['dostawca'][:24]:<26} {inv['kwota']:>10,.0f}  {icon} {dec:<10} {res['decision'].get('risk_level','?'):<10} {flags}")

print("\n✅ Demo zakończone.")