"""
pipeline.py — Orchestrator pipeline'u
======================================
Łączy 4 agentów w sekwencyjny pipeline.

Odpal samodzielnie żeby przetestować pełny pipeline na jednej fakturze:
    python pipeline.py
"""

import time
from agents import document_agent, rag_agent, decision_agent, reporter_agent


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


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


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_invoice = {
        "id": "FV/TEST/001",
        "dostawca": "Microsoft Sp. z o.o.",
        "nip": "527-020-07-46",
        "opis": "Licencja Microsoft Azure — subskrypcja miesięczna, usługi chmurowe",
        "kwota": 8500.0,
        "waluta": "PLN",
        "data": "2024-11-15",
        "scenariusz": "✅ test",
    }
    print("Test: Pełny pipeline na jednej fakturze\n")
    run_pipeline(test_invoice)
    print("\n✅ Pipeline OK.")
