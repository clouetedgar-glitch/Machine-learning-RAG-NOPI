"""
RAG local avec Ollama — version simplifiée
Formats supportés : Excel (.xlsx/.xls/.xlsm), TXT, CSV, PDF

Usage en bibliothèque (import depuis un autre script) :
    from rag_ollama import SimpleRAGIndex, build_prompt, ask_ollama, chunk_text, OLLAMA_MODEL

Usage en mode interactif (lancé directement) :
    python rag_ollama.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://10.31.56.56:11434")
OLLAMA_MODEL    = os.environ.get("OLLAMA_MODEL",    "mistral-small3.2:latest")
OLLAMA_TIMEOUT  = float(os.environ.get("OLLAMA_TIMEOUT", "120"))

CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200
TOP_K         = 5

# ─────────────────────────────────────────
# SCÉNARIOS
# Ajouter autant de scénarios que nécessaire.
# "sources" = liste de fichiers dans DATA_DIR (Excel, TXT, CSV ou PDF)
# "prompt"  = instruction envoyée au modèle avec le contexte
# ─────────────────────────────────────────
SCENARIOS: dict[int, dict] = {
    1: {
        "name": "Psychotechniques NOPI",
        "sources": ["psychotechniques.csv"],
        "prompt": (
            "Réponds uniquement en te basant sur le CSV fourni. "
            "Si l'information est absente, réponds : Je ne sais pas. "
            "La réponse attendue est l'aide pédagogique et le prompt NOPI associé, "
            "avec le numéro de chaque recommandation."
        ),
    },
    2: {
        "name": "Contenu formation (Zoning / Sécurité)",
        "sources": [
            "FORM-CT-111_A0_Zoning_et_ATA.txt",
            "44-FORM-CT-042_A5 - Sécurité (1).txt",
        ],
        "prompt": (
            "Réponds uniquement en te basant sur les documents fournis. "
            "Si l'information est absente, réponds : Je ne sais pas. "
            "Donne une réponse exacte, claire et précise."
        ),
    },
    # Exemple pour ajouter un scénario PDF :
    # 3: {
    #     "name": "Référentiel CQPM",
    #     "sources": ["referentiel_cqpm.pdf"],
    #     "prompt": "Réponds uniquement en te basant sur le document PDF fourni.",
    # },
}

_OLLAMA_USAGE: dict[str, int] = {
    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0
}


# ─────────────────────────────────────────
# CHARGEMENT & DÉCOUPAGE DES DOCUMENTS
# ─────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe un texte en morceaux avec chevauchement."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def _to_chunks(text: str, source: str, source_name: str) -> list[dict]:
    return [
        {"text": piece, "source": source, "source_name": source_name, "chunk_id": i}
        for i, piece in enumerate(chunk_text(text), 1)
    ]


def _load_txt(path: str) -> list[dict]:
    with open(path, encoding="utf-8", errors="ignore") as f:
        return _to_chunks(f.read(), path, os.path.basename(path))


def _load_csv(path: str) -> list[dict]:
    df = None
    for enc in ["utf-8", "latin-1", "windows-1252", "cp1252"]:
        try:
            df = pd.read_csv(path, encoding=enc, on_bad_lines="skip", engine="python")
            break
        except Exception:
            continue
    if df is None:
        print(f"[CSV SKIP] Impossible de lire : {path}")
        return []
    text = df.fillna("").astype(str).to_string(index=False)
    return _to_chunks(text, path, os.path.basename(path))


def _load_excel(path: str) -> list[dict]:
    chunks = []
    try:
        sheets = pd.read_excel(path, sheet_name=None)
        for sheet_name, df in sheets.items():
            text = f"SHEET: {sheet_name}\n" + df.fillna("").astype(str).to_string(index=False)
            chunks.extend(_to_chunks(text, f"{path}::{sheet_name}", f"{os.path.basename(path)}::{sheet_name}"))
    except Exception as e:
        print(f"[EXCEL SKIP] {path} ->{e}")
    return chunks


def _load_pdf(path: str) -> list[dict]:
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError:
            print(f"[PDF SKIP] pypdf non installé ->pip install pypdf")
            return []
    try:
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return _to_chunks(text, path, os.path.basename(path))
    except Exception as e:
        print(f"[PDF SKIP] {path} ->{e}")
        return []


_LOADERS = {
    ".txt":  _load_txt,
    ".csv":  _load_csv,
    ".xlsx": _load_excel,
    ".xls":  _load_excel,
    ".xlsm": _load_excel,
    ".pdf":  _load_pdf,
}


def load_documents(data_dir: str, filenames: list[str] | None = None) -> list[dict]:
    """
    Charge les documents depuis data_dir.
    - filenames : liste de noms de fichiers spécifiques (dans data_dir).
    - Si None, charge tous les fichiers supportés dans le dossier.
    """
    if filenames:
        paths = [os.path.join(data_dir, f) for f in filenames]
    else:
        paths = []
        for ext in _LOADERS:
            paths.extend(glob.glob(os.path.join(data_dir, "**", f"*{ext}"), recursive=True))

    all_chunks: list[dict] = []
    for path in paths:
        if not os.path.exists(path):
            print(f"[SKIP] Introuvable : {path}")
            continue
        ext = os.path.splitext(path)[1].lower()
        loader = _LOADERS.get(ext)
        if not loader:
            print(f"[SKIP] Format non supporté : {path}")
            continue
        chunks = loader(path)
        all_chunks.extend(chunks)
        print(f"[OK] {os.path.basename(path)} ->{len(chunks)} chunks")

    return all_chunks


# ─────────────────────────────────────────
# INDEX TF-IDF (vectorisation locale)
# ─────────────────────────────────────────
class SimpleRAGIndex:
    """Index TF-IDF simple — rapide, sans modèle externe."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[tuple]:
        q_vec = self.vectorizer.transform([question])
        sims  = cosine_similarity(q_vec, self.matrix).flatten()
        idx   = np.argsort(-sims)[:top_k]
        return [(self.chunks[i], float(sims[i])) for i in idx]


# ─────────────────────────────────────────
# CONSTRUCTION DU PROMPT
# ─────────────────────────────────────────
def build_prompt(question: str, retrieved: list[tuple], rag_prompt: str | None = None) -> str:
    context = "\n\n".join(
        f"[Source {i}] {c['source_name']} / chunk {c['chunk_id']} (score={s:.3f})\n{c['text']}"
        for i, (c, s) in enumerate(retrieved, 1)
    )
    instruction = rag_prompt or (
        "Tu dois répondre UNIQUEMENT avec les informations du CONTEXTE ci-dessous.\n"
        "Si la réponse n'est pas dans le contexte, réponds exactement : Je ne sais pas."
    )
    return (
        f"{instruction}\n\n"
        f"CONTEXTE:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"Réponse (précise, avec source [Source X] quand possible):\n"
    )


# ─────────────────────────────────────────
# APPEL OLLAMA
# ─────────────────────────────────────────
def ask_ollama(
    prompt: str,
    model_name: str = OLLAMA_MODEL,
    generation_options: dict | None = None,
) -> str:
    """Envoie le prompt à Ollama et retourne la réponse texte."""
    payload: dict = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Réponds UNIQUEMENT à partir du CONTEXTE fourni. "
                    "Si l'information est absente, réponds exactement : Je ne sais pas."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }

    options: dict = {}
    for key, cast in [
        ("temperature",    float),
        ("top_p",          float),
        ("top_k",          int),
        ("repeat_penalty", float),
        ("num_predict",    int),
    ]:
        val = (generation_options or {}).get(key)
        if val is not None:
            options[key] = cast(val)
    if options:
        payload["options"] = options

    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
        response_text     = data.get("message", {}).get("content", "").strip()
        prompt_tokens     = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        _OLLAMA_USAGE["prompt_tokens"]     += prompt_tokens
        _OLLAMA_USAGE["completion_tokens"] += completion_tokens
        _OLLAMA_USAGE["total_tokens"]      += prompt_tokens + completion_tokens
        _OLLAMA_USAGE["calls"]             += 1
        return response_text

    except requests.exceptions.ConnectionError as e:
        return f"[ERREUR] Ollama non accessible sur {OLLAMA_BASE_URL} : {e}"
    except Exception as e:
        return f"[ERREUR] {e}"


def get_ollama_usage() -> dict:
    return dict(_OLLAMA_USAGE)


# ─────────────────────────────────────────
# MODE INTERACTIF (python rag_ollama.py)
# ─────────────────────────────────────────
if __name__ == "__main__":
    print(f"Ollama : {OLLAMA_BASE_URL}  |  Modèle : {OLLAMA_MODEL}\n")

    print("Scénarios disponibles :")
    for num, cfg in SCENARIOS.items():
        print(f"  {num}) {cfg['name']}  [{', '.join(cfg['sources'])}]")

    while True:
        raw = input("\nChoisir un scénario : ").strip()
        if raw.isdigit() and int(raw) in SCENARIOS:
            scenario = SCENARIOS[int(raw)]
            break
        print("Choix invalide.")

    chunks = load_documents(DATA_DIR, filenames=scenario["sources"])
    if not chunks:
        print("[ERREUR] Aucun chunk chargé. Vérifiez les fichiers sources.")
        raise SystemExit(1)

    index = SimpleRAGIndex(chunks)
    print(f"\n[OK] {len(chunks)} chunks indexés.")

    while True:
        try:
            question = input("\nQuestion (Entrée vide pour quitter) : ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not question:
            break

        retrieved = index.retrieve(question, top_k=TOP_K)
        prompt    = build_prompt(question, retrieved, rag_prompt=scenario["prompt"])
        answer    = ask_ollama(prompt)

        print(f"\n=== Réponse ===\n{answer}")

        usage = get_ollama_usage()
        print(
            f"\n[Tokens] prompt={usage['prompt_tokens']} | "
            f"completion={usage['completion_tokens']} | total={usage['total_tokens']}"
        )
        print("\n=== Sources utilisées ===")
        for i, (chunk, score) in enumerate(retrieved, 1):
            print(f"  {i}. {chunk['source_name']} (score={score:.3f})")

    print("\nTerminé.")
