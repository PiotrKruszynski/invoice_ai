# AI Invoice Agent — warsztaty

Multi-agent pipeline do automatycznej analizy faktur: kategoryzacja, sprawdzanie polityki firmy (RAG), podejmowanie decyzji, raportowanie.

## Stack technologiczny

- **LLM**: Llama 3.3 70B (Groq API — darmowy)
- **Embeddings**: sentence-transformers (lokalny, multilingual)
- **Baza wektorowa**: ChromaDB (in-memory)
- **Framework**: LangChain

## Setup

### 1. Sklonuj repozytorium

```bash
git clone https://gitlab.com/tomasz.romanowski/use_case.git
cd use_case
```

### 2. Stwórz i aktywuj virtual environment

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### 3. Zainstaluj zależności

```bash
pip install -r requirements.txt
```

> Pierwsze uruchomienie pobierze model embeddings (~120MB). Wymaga internetu.

### 4. Klucz API (Groq)

1. Wejdź na https://console.groq.com
2. Zarejestruj się (darmowe)
3. Wygeneruj API key
4. Stwórz plik `.env` w katalogu projektu:

```
GROQ_API_KEY=gsk_tutaj_wklej_swoj_klucz
```

### 5. Sprawdź czy działa

```bash
python config.py
```

Powinno wypisać:
```
✅ Klucz API załadowany
✅ LLM gotowy (Llama 3.3 70B @ Groq)
✅ Embeddings gotowe
```

## Struktura projektu

```
config.py        — konfiguracja LLM i embeddings
knowledge.py     — baza wiedzy firmy (ChromaDB)
agents.py        — 4 agenty AI (Document, RAG, Decision, Reporter)
pipeline.py      — orchestrator łączący agentów
run_all.py       — pełne demo (5 scenariuszy)

notebooks/
  1_config.ipynb       — setup krok po kroku
  2_knowledge.ipynb    — baza wiedzy i wyszukiwanie semantyczne
  3_agents.ipynb       — definicje i testy agentów
  4_pipeline.ipynb     — pipeline od faktury do raportu
  5_run_all.ipynb      — 5 scenariuszy demo
  exercises.ipynb      — zadania do samodzielnego rozwiązania
```

## Jak korzystać

### Opcja A: Jupyter Notebooks (zalecane na warsztaty)

```bash
pip install jupyter
jupyter notebook
```

Otwórz `notebooks/1_config.ipynb` i uruchamiaj komórki po kolei.

### Opcja B: Skrypty Python

```bash
python config.py       # test połączenia
python knowledge.py    # test bazy wiedzy
python agents.py       # test jednego agenta
python pipeline.py     # pełny pipeline na 1 fakturze
python run_all.py      # wszystkie 5 scenariuszy
```

## Troubleshooting

| Problem | Rozwiązanie |
|---------|-------------|
| `ModuleNotFoundError` | Upewnij się że venv jest aktywny i zrobiłeś `pip install -r requirements.txt` |
| `GROQ_API_KEY` error | Sprawdź czy plik `.env` istnieje i zawiera klucz |
| Emoji się nie wyświetlają (Windows) | Uruchom z `set PYTHONIOENCODING=utf-8` przed komendą |
| `Rate limit exceeded` | Groq free tier: max 30 req/min. Poczekaj chwilę i spróbuj ponownie |
| Długie pierwsze uruchomienie | Model embeddings (~120MB) pobiera się raz, potem jest cache'owany |
