"""
agents.py — Definicje 4 agentów AI
===================================
Document Agent, RAG Agent, Decision Agent, Reporter Agent.

Odpal samodzielnie żeby przetestować Document Agent na jednej fakturze:
    python agents.py
"""

import json
import time
from langchain_core.messages import HumanMessage
from config import llm, log, log_prompt, log_response
from knowledge import retriever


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


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_invoice = {
        "id": "FV/TEST/001",
        "dostawca": "Microsoft Sp. z o.o.",
        "nip": "527-020-07-46",
        "opis": "Licencja Microsoft Azure — subskrypcja miesięczna",
        "kwota": 8500.0,
        "waluta": "PLN",
        "data": "2024-11-15",
        "scenariusz": "test",
    }
    print("Test: Document Agent na jednej fakturze\n")
    result = document_agent(test_invoice)
    print(f"\n✅ Agents OK — wynik: {json.dumps(result, ensure_ascii=False, indent=2)}")
