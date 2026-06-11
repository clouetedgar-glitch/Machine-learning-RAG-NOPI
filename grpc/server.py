"""
Serveur gRPC unique — route vers ML ou RAG selon type_requete dans le JSON.
Lance avec : python server.py
"""

import json
import os
import sys
import threading
import time
from concurrent import futures

import pandas as pd

import grpc
import service_pb2
import service_pb2_grpc

# ── Chemins vers les deux projets ────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
ML_SCRIPTS  = os.path.join(_HERE, "..", "CQPM_ML", "scripts")
RAG_DIR     = os.path.join(_HERE, "..", "rag-local", "rag-local")

for p in (ML_SCRIPTS, RAG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from ml_core import MLPredictor
from rag_ollama import (
    DATA_DIR, OLLAMA_MODEL, SCENARIOS, TOP_K,
    SimpleRAGIndex, ask_ollama, build_prompt,
    get_ollama_usage, load_documents,
)

EXCEL_PATH      = os.environ.get(
    "ML_EXCEL_PATH",
    r"C:\Users\2026.CLOUET.Edgar\Downloads\CQPM_ML\data\fichier_entrainement.xlsx"
)
CHATBOT_DIR     = os.path.join(RAG_DIR, "data", "CHATBOT_DONNEES")
PSYCHOTECH_CSV  = os.path.join(DATA_DIR, "psychotechniques.csv")
PORT            = int(os.environ.get("CQPM_PORT", "5052"))

_PROMPT_ML = (
    "Réponds uniquement en te basant sur le CSV fourni dans le CONTEXTE. "
    "Rédige en phrases complètes, sans tirets ni liste à puces. "
    "Si l'information est absente, réponds : Je ne sais pas."
)
_PROMPT_CHATBOT = (
    "Réponds uniquement en te basant sur les documents fournis. "
    "Si l'information est absente, réponds : Je ne sais pas. "
    "Donne une réponse exacte, claire et précise."
)


# ── État partagé (protégé par un verrou pour le rechargement à chaud) ────
_lock  = threading.RLock()
_state = {"ml": None, "psycho_index": None}


def _load_from_excel(excel_path: str):
    """Charge le MLPredictor et l'index RAG psychotech depuis l'Excel."""
    ml = MLPredictor(excel_path)

    df_psycho  = pd.read_excel(excel_path, sheet_name="psychotech_aide", engine="openpyxl")
    text       = df_psycho.fillna("").astype(str).to_string(index=False)
    chunks     = [
        {"text": text[s:s + 1000], "source": excel_path, "source_name": "psychotech_aide", "chunk_id": i}
        for i, s in enumerate(range(0, len(text), 800), 1)
    ]
    psycho_idx = SimpleRAGIndex(chunks) if chunks else None
    print(f"  {len(chunks)} chunks psychotech_aide chargés.")
    return ml, psycho_idx


def _watch_excel(excel_path: str, interval: int = 10):
    """Thread de surveillance : recharge si le fichier Excel est modifié."""
    last_mtime = os.path.getmtime(excel_path)
    while True:
        time.sleep(interval)
        try:
            mtime = os.path.getmtime(excel_path)
            if mtime != last_mtime:
                print(f"\n[Serveur] Modification détectée sur {os.path.basename(excel_path)} — rechargement…")
                ml, psycho_idx = _load_from_excel(excel_path)
                with _lock:
                    _state["ml"]           = ml
                    _state["psycho_index"] = psycho_idx
                last_mtime = mtime
                print("[Serveur] Rechargement terminé — prêt.\n")
        except Exception as e:
            print(f"[Serveur] Erreur lors du rechargement : {e}")


# ── Initialisation au démarrage ──────────────────────────────────────────
print("[Serveur] Chargement initial depuis l'Excel…")
_ml_init, _psycho_init = _load_from_excel(EXCEL_PATH)
_state["ml"]           = _ml_init
_state["psycho_index"] = _psycho_init

print("[Serveur] Chargement index RAG — chatbot (CHATBOT_DONNEES)…")
_chatbot_chunks = load_documents(CHATBOT_DIR)
_chatbot_index  = SimpleRAGIndex(_chatbot_chunks) if _chatbot_chunks else None
print(f"  {len(_chatbot_chunks)} chunks chargés.")

# Lancer le thread de surveillance (daemon = s'arrête avec le serveur)
_watcher = threading.Thread(target=_watch_excel, args=(EXCEL_PATH,), daemon=True)
_watcher.start()
print(f"[Serveur] Surveillance du fichier Excel active (vérification toutes les 10s).")

print("[Serveur] Prêt.\n")


# ── Servicer ─────────────────────────────────────────────────────────────
class CQPMServicer(service_pb2_grpc.CQPMServiceServicer):

    def Process(self, request, context):
        try:
            data = json.loads(request.json_content)
        except json.JSONDecodeError as e:
            return service_pb2.ResponseData(error=f"JSON invalide : {e}")

        type_req = data.get("type_requete", {}).get("nom", "ML").upper()

        if type_req == "ML":
            return self._handle_ml(data)
        elif type_req == "RAG":
            return self._handle_rag(data)
        else:
            return service_pb2.ResponseData(error=f"type_requete inconnu : {type_req} (valeurs : ML, RAG)")

    # ── Mode ML : prédiction temps + explication RAG ─────────────────
    def _handle_ml(self, data: dict) -> service_pb2.ResponseData:
        with _lock:
            ml           = _state["ml"]
            psycho_index = _state["psycho_index"]
        try:
            result = ml.predict(data)
        except Exception as e:
            return service_pb2.ResponseData(type_requete="ML", error=str(e))

        modules = [
            service_pb2.ModulePrediction(
                module_numero  = m["module_numero"],
                module_nom     = m["module_nom"],
                temps_predit   = m["temps_predit"],
                temps_standard = m["temps_standard"],
                ecart          = m["ecart"],
            )
            for m in result["predictions"]
        ]

        # Questions RAG construites depuis les résultats ML
        diff_lines  = "\n".join(f"  - {d}" for d in result["difficultes"]) or "  Aucune difficulté majeure."
        ecart_lines = "\n".join(
            f"  - {m['module_nom']} : prédit {m['temps_predit']:.1f}h / standard {m['temps_standard']:.1f}h ({m['ecart']})"
            for m in sorted(result["predictions"], key=lambda x: abs(x["temps_predit"] - x["temps_standard"]), reverse=True)[:5]
        )
        diff_total = result["total_predit"] - result["total_standard"]

        question_aides = (
            f"Un apprenant présente les difficultés autodéclarées suivantes :\n{diff_lines}\n\n"
            "Ses modules avec les plus grands écarts au temps standard :\n"
            f"{ecart_lines}\n\n"
            f"Temps total prédit : {result['total_predit']:.1f}h — Standard : {result['total_standard']:.1f}h "
            f"(écart {diff_total:+.1f}h).\n\n"
            "Propose des aides pédagogiques et prompts NOPI adaptés. Rédige en phrases complètes, sans liste à puces."
        )

        psycho_lines = "\n".join(
            f"  - {item['critere']} : {item['score_obtenu']}/10"
            for item in data.get("resultats_psychotechnique", [])
        )
        all_ecart_lines = "\n".join(
            f"  - {m['module_nom']} : prédit {m['temps_predit']:.1f}h / standard {m['temps_standard']:.1f}h ({m['ecart']})"
            for m in result["predictions"]
        )
        question_expl = (
            f"Un apprenant a les scores psychotechniques suivants :\n{psycho_lines}\n\n"
            "Les prédictions IA de son temps de formation :\n"
            f"{all_ecart_lines}\n\n"
            "Explique en paragraphes pourquoi les temps diffèrent du standard selon le profil psychotechnique."
        )

        aides_rag = self._ask_psycho(question_aides, psycho_index)
        expl_rag  = self._ask_psycho(question_expl,  psycho_index)

        return service_pb2.ResponseData(
            type_requete      = "ML",
            apprenant_nom     = result["apprenant_nom"],
            modules           = modules,
            total_predit      = result["total_predit"],
            total_standard    = result["total_standard"],
            difficultes       = result["difficultes"],
            explication       = expl_rag,
            aides_pedagogiques= aides_rag,
            error             = "",
        )

    # ── Mode RAG : chatbot pur ────────────────────────────────────────
    def _handle_rag(self, data: dict) -> service_pb2.ResponseData:
        # Accepte "question" à la racine ou imbriqué dans "prompt"
        question = (
            data.get("question")
            or data.get("prompt", {}).get("question", "")
        ).strip()
        if not question:
            return service_pb2.ResponseData(
                type_requete="RAG",
                error="Champ 'question' manquant dans le JSON pour une requête RAG."
            )

        top_k = int(data.get("top_k", TOP_K))
        reponse, sources = self._ask_chatbot_with_sources(question, top_k)

        return service_pb2.ResponseData(
            type_requete   = "RAG",
            reponse_chatbot= reponse,
            sources        = sources,
            error          = "",
        )

    # ── Helpers RAG — psychotechniques (utilisé par ML) ──────────────
    def _ask_psycho(self, question: str, psycho_index, top_k: int = 6) -> str:
        if psycho_index is None:
            return "Index psychotechniques indisponible."
        retrieved = psycho_index.retrieve(question, top_k=top_k)
        prompt    = build_prompt(question, retrieved, rag_prompt=_PROMPT_ML)
        return ask_ollama(prompt, model_name=OLLAMA_MODEL)

    # ── Helpers RAG — chatbot (utilisé par RAG pur) ───────────────────
    def _ask_chatbot_with_sources(self, question: str, top_k: int = TOP_K):
        if _chatbot_index is None:
            return "Index chatbot indisponible (dossier CHATBOT_DONNEES vide ?).", []
        retrieved = _chatbot_index.retrieve(question, top_k=top_k)
        prompt    = build_prompt(question, retrieved, rag_prompt=_PROMPT_CHATBOT)
        answer    = ask_ollama(prompt, model_name=OLLAMA_MODEL)
        sources   = [f"{c['source_name']} (chunk {c['chunk_id']}, score={s:.3f})" for c, s in retrieved]
        return answer, sources


# ── Lancement ────────────────────────────────────────────────────────────
def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    service_pb2_grpc.add_CQPMServiceServicer_to_server(CQPMServicer(), server)
    server.add_insecure_port(f"[::]:{PORT}")
    server.start()
    print(f"[Serveur] En écoute sur le port {PORT}")
    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    serve()
