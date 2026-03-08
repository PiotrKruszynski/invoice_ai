"""
run_all.py — Główne demo (wszystkie 5 scenariuszy)
===================================================
Punkt wejścia do pełnego demo:
    python run_all.py

Wyłącz verbose logi:
    VERBOSE=0 python run_all.py
"""

from pipeline import run_pipeline
from agents import document_agent, rag_agent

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
