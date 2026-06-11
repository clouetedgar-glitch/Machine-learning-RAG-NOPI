"""
Client gRPC — envoie un JSON apprenant au serveur unique.

Usage :
    python client.py <chemin_vers_apprenant.json>

Exemple :
    python client.py ..\\CQPM_ML\\data\\Apprenant\\jean_dupont_export.json
"""

import json
import os
import sys

import grpc
import service_pb2
import service_pb2_grpc

SERVER_ADDR = os.environ.get("CQPM_ADDR", "localhost:5052")


def send_request(json_path: str):
    with open(json_path, encoding="utf-8") as f:
        json_content = f.read()
    data = json.loads(json_content)

    with grpc.insecure_channel(SERVER_ADDR) as channel:
        stub    = service_pb2_grpc.CQPMServiceStub(channel)
        resp    = stub.Process(service_pb2.RequestData(json_content=json_content))

    if resp.error:
        print(f"[ERREUR] {resp.error}")
        return

    # ── Réponse ML ───────────────────────────────────────────────────
    if resp.type_requete == "ML":
        print(f"\n{'='*60}")
        print(f"Apprenant : {resp.apprenant_nom}")
        print('='*60)

        print("\nTemps prédits :")
        for m in resp.modules:
            print(f"  {m.module_nom:<55} prédit={m.temps_predit:.2f}h  std={m.temps_standard:.2f}h  écart={m.ecart}")

        diff = resp.total_predit - resp.total_standard
        print(f"\nTotal prédit   : {resp.total_predit:.2f}h")
        print(f"Total standard : {resp.total_standard:.2f}h")
        print(f"Différence     : {diff:+.2f}h")

        if resp.difficultes:
            print("\nDifficultés psychotechniques :")
            for d in resp.difficultes:
                print(f"  - {d}")

        print(f"\n{'─'*60}")
        print("Aides pédagogiques :")
        print(resp.aides_pedagogiques)

        print(f"\n{'─'*60}")
        print("Explication des prédictions :")
        print(resp.explication)

        # Sauvegarde JSON
        _save_ml_result(data, resp)

    # ── Réponse RAG ──────────────────────────────────────────────────
    elif resp.type_requete == "RAG":
        print(f"\n{'='*60}")
        print("Réponse du chatbot :")
        print('='*60)
        print(resp.reponse_chatbot)
        if resp.sources:
            print("\nSources utilisées :")
            for s in resp.sources:
                print(f"  - {s}")


def _save_ml_result(data: dict, resp):
    output_dir = os.path.join(
        os.path.dirname(__file__),
        "..", "CQPM_ML", "data", "Predictions_Apprenant"
    )
    os.makedirs(output_dir, exist_ok=True)
    prenom   = data.get("apprenant", {}).get("prenom", "").strip().replace(" ", "_")
    nom      = data.get("apprenant", {}).get("nom",    "").strip().replace(" ", "_")
    out_path = os.path.join(output_dir, f"{prenom}_{nom}_predictions.json")

    output = {
        "apprenant": data.get("apprenant", {}),
        "formation": data.get("formation", {}),
        "temps_predit_ia": [
            {
                "module_numero":   m.module_numero,
                "module_nom":      m.module_nom,
                "temps_predit_ia": m.temps_predit,
                "temps_standard":  m.temps_standard,
                "ecart":           m.ecart,
            }
            for m in resp.modules
        ],
        "explication_predictions": resp.explication,
        "aides_pedagogiques":      resp.aides_pedagogiques,
    }
    with open(out_path, "w", encoding="utf-8") as fout:
        json.dump(output, fout, ensure_ascii=False, indent=4)
    print(f"\nFichier JSON généré : {out_path}")


def _pick_file() -> str:
    import glob
    default_dir = os.path.join(
        os.path.dirname(__file__),
        "..", "CQPM_ML", "data", "Apprenant"
    )
    files = sorted(glob.glob(os.path.join(default_dir, "*.json")))
    if not files:
        print(f"Aucun fichier JSON trouvé dans {default_dir}")
        sys.exit(1)
    if len(files) == 1:
        return files[0]
    print("\nFichiers disponibles :")
    for i, f in enumerate(files, 1):
        print(f"  {i}) {os.path.basename(f)}")
    while True:
        choice = input(f"Choisir (1-{len(files)}) : ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1]
        print("  Choix invalide.")


if __name__ == "__main__":
    # Si un fichier est passé en argument, mode one-shot
    if len(sys.argv) >= 2:
        send_request(sys.argv[1])
        sys.exit(0)

    # Sinon mode interactif — boucle sans redémarrer le serveur
    print(f"Client connecté à {SERVER_ADDR}  (Ctrl+C pour quitter)\n")
    while True:
        try:
            json_path = _pick_file()
            send_request(json_path)
            print("\n" + "─" * 60)
            again = input("Traiter un autre fichier ? (o/n) : ").strip().lower()
            if again != "o":
                break
        except KeyboardInterrupt:
            break
    print("Au revoir.")
