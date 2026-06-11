"""
Logique ML extraite de predictions_temps.py — utilisable comme module.
Instancier MLPredictor une fois au démarrage (charge l'Excel et entraîne les modèles),
puis appeler predict(json_data) pour chaque apprenant.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

SHEET_PARCOURS   = "parcours_standard"
SHEET_PSYCHOTECH = "psychotech_eval"
SHEET_EPF        = "EPF_eval"
SHEET_RTEMPS     = "Rtemps"
RC_SHEETS        = ["RC1", "RC2", "RC3", "RC4", "RC5", "RC6", "RC7", "RC8", "RC9"]
MIN_SAMPLES      = 5

_JSON_CRITERE_TO_FEATURE: dict[str, str] = {
    "difficultesdattentionetdeconcentrationautodeclarees": "Attention et concentration",
    "difficultesaretenirlsinformationsautodeclarees":      "Mémoire",
    "motivationdelapprenantperiod":                        "Motivation intrinsèque et extrinsèque",
    "confianceensescapacitesareussirautodeclareeperiod":   "Confiance en ses capacités",
    "inquietudeetstressen debutdeformationautodeclares":   "Anxiété et stress en début de formation",
    "conditionsmateriellesetenvironnementdetudeordinateurconnexioninternetssupportspedagogiquestempssoutienfamilialautodeclarees": "Conditions matérielles et environnement d'étude (ordinateur, connexion internet, supports pédagogiques, temps, soutien familial)",
    "connaissancesprealab lesenma thematiqueetfrancaisperiod": "Connaissances préalables en mathématique et français",
    "aptitudeaspatialiserm entalementdesplansperiod":      "Capacités de spatialisation",
}

_JSON_DIFFICULTY_THRESHOLDS: dict[str, tuple] = {
    "difficultesdattentionetdeconcentrationautodeclarees":  ("haut", 5),
    "difficultesaretenirlsinformationsautodeclarees":        ("haut", 5),
    "motivationdelapprenantperiod":                          ("bas",  5),
    "confianceensescapacitesareussirautodeclareeperiod":     ("bas",  4),
    "inquietudeetstressen debutdeformationautodeclares":     ("haut", 6),
    "conditionsmateriellesetenvironnementdetudeordinateurconnexioninternetssupportspedagogiquestempssoutienfamilialautodeclarees": ("bas", 4),
    "connaissancesprealab lesenma thematiqueetfrancaisperiod": ("bas", 4),
    "aptitudeaspatialiserm entalementdesplansperiod":        ("bas",  4),
}

_EPF_LETTER_TO_NUM: dict[str, float] = {"A": 1.0, "ECA": 0.5, "NA": 0.0}


# ─────────────────────────────────────────────────────────────────────────
# UTILITAIRES
# ─────────────────────────────────────────────────────────────────────────
def _clean_text(v) -> str:
    s = unicodedata.normalize("NFKC", str(v))
    s = s.replace(" ", " ").replace("’", "'").replace("‘", "'").replace("`", "'")
    return " ".join(s.split()).strip()


def normalize_key(v) -> str:
    s = _clean_text(v)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c for c in s.lower() if c.isalnum())


def _strip_duplicate_suffix(name: str) -> str:
    return re.sub(r"\.\d+$", "", name)


def _epf_score(item: dict) -> float:
    val = item.get("valeur_numerique")
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    return _EPF_LETTER_TO_NUM.get(str(item.get("score", "NA")).upper(), 0.0)


# ─────────────────────────────────────────────────────────────────────────
# CLASSE PRINCIPALE
# ─────────────────────────────────────────────────────────────────────────
class MLPredictor:
    """
    Charge l'Excel d'entraînement et entraîne les modèles une seule fois.
    Appeler predict(json_data) pour chaque nouvel apprenant.
    """

    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        print(f"[ML] Chargement de {excel_path}…")
        self._load_excel()
        self._train_models()
        print(f"[ML] {len(self.models)} modèles prêts.")

    # ── Chargement Excel ─────────────────────────────────────────────
    def _load_excel(self):
        xl = pd.ExcelFile(self.excel_path, engine="openpyxl")
        available = set(xl.sheet_names)

        # Parcours standard
        df_ps = pd.read_excel(xl, sheet_name=SHEET_PARCOURS, header=0)
        df_ps.columns = [_clean_text(c) for c in df_ps.columns]
        df_ps["TITRE"]  = df_ps["TITRE"].apply(lambda x: _clean_text(x) if pd.notna(x) else x)
        df_ps["CENTRE"] = df_ps["CENTRE"].apply(lambda x: _clean_text(x) if pd.notna(x) else x)
        df_ps["TEMPS"]  = pd.to_numeric(df_ps["TEMPS"], errors="coerce").fillna(0)

        # Détection des sites
        centre_to_site: dict[str, Optional[str]] = {}
        for centre_raw in df_ps["CENTRE"].dropna().unique():
            centre_clean = _clean_text(str(centre_raw))
            key = normalize_key(centre_clean)
            if "touscentre" in key:
                centre_to_site[centre_clean] = None
            else:
                without_acc = unicodedata.normalize("NFKD", centre_clean)
                without_acc = "".join(c for c in without_acc if not unicodedata.combining(c))
                centre_to_site[centre_clean] = without_acc.upper().strip()
        self._centre_to_site = centre_to_site

        # Table temps standard et lookup site
        self.standard_map: dict[str, tuple[float, Optional[str]]] = {}
        self._module_site_lookup: dict[str, list] = {}
        for _, row in df_ps.dropna(subset=["TITRE"]).iterrows():
            key  = normalize_key(row["TITRE"])
            site = self._site_for_centre(str(row["CENTRE"]))
            self.standard_map[key] = (float(row["TEMPS"]), site)
            self._module_site_lookup.setdefault(key, []).append(site)

        # Psychotechniques
        self.psycho_features: list[str] = []
        self._df_psycho: Optional[pd.DataFrame] = None
        if SHEET_PSYCHOTECH in available:
            df_psy = pd.read_excel(xl, sheet_name=SHEET_PSYCHOTECH, header=0)
            df_psy.columns = [_clean_text(c) for c in df_psy.columns]
            id_col = df_psy.columns[0]
            df_psy = df_psy.set_index(id_col).apply(pd.to_numeric, errors="coerce")
            self.psycho_features = list(df_psy.columns)
            self._df_psycho = df_psy

        # EPF
        self.epf_features: list[str] = []
        self._df_epf: Optional[pd.DataFrame] = None
        if SHEET_EPF in available:
            df_epf_raw = pd.read_excel(xl, sheet_name=SHEET_EPF, header=None)
            cols_epf: list[str] = []
            current_rc = ""
            for rc_v, sub_v in zip(df_epf_raw.iloc[0, 1:], df_epf_raw.iloc[1, 1:]):
                if pd.notna(rc_v):
                    current_rc = _clean_text(str(rc_v))
                sub = _clean_text(str(sub_v)) if pd.notna(sub_v) else ""
                cols_epf.append(f"EPF | {current_rc} | {sub}")
            data_epf = df_epf_raw.iloc[2:].copy()
            ids_epf  = data_epf.iloc[:, 0].values
            data_epf = data_epf.iloc[:, 1:].copy()
            data_epf.columns = cols_epf
            data_epf.index   = ids_epf
            _epf_encode = {
                normalize_key("Acquis"): 1.0,
                normalize_key("En cours d'acquisition"): 0.5,
                normalize_key("Non acquis"): 0.0,
            }
            for col in data_epf.columns:
                data_epf[col] = data_epf[col].apply(
                    lambda v: _epf_encode.get(normalize_key(str(v)), np.nan) if pd.notna(v) else np.nan
                )
            self.epf_features = cols_epf
            self._df_epf = data_epf

        if not self.psycho_features and not self.epf_features:
            raise ValueError("Aucune feature disponible (psychotech_eval / EPF_eval manquants).")

        # Temps réels (targets)
        df_rt = pd.read_excel(xl, sheet_name=SHEET_RTEMPS, header=None)
        module_names = [_clean_text(str(n)) for n in df_rt.iloc[1, 1:]]
        seen: dict[str, int] = {}
        final_cols: list[str] = []
        for name in module_names:
            if name in seen:
                seen[name] += 1
                final_cols.append(f"{name}.{seen[name]}")
            else:
                seen[name] = 0
                final_cols.append(name)
        data_rt = df_rt.iloc[2:].copy()
        ids_rt  = data_rt.iloc[:, 0].values
        temps   = data_rt.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        temps.columns = final_cols
        temps.index   = ids_rt
        self._df_temps = temps
        self._final_module_cols = final_cols

        # Assemblage des features
        parts = []
        if self._df_psycho is not None:
            parts.append(self._df_psycho.reindex(self._df_temps.index))
        if self._df_epf is not None:
            parts.append(self._df_epf.reindex(self._df_temps.index))
        self._df_features = pd.concat(parts, axis=1)
        self.all_feature_names: list[str] = list(self._df_features.columns)

    # ── Entraînement ─────────────────────────────────────────────────
    def _train_models(self):
        self.models:        dict[str, RandomForestRegressor] = {}
        self.mae_by_target: dict[str, float] = {}
        X = self._df_features.copy()
        Y = self._df_temps.copy()
        for target in self._final_module_cols:
            if target not in Y.columns:
                continue
            y_s = Y[target]
            mask = y_s.notna()
            X_t, y_t = X.loc[mask].fillna(0), y_s.loc[mask]
            if len(y_t) < MIN_SAMPLES:
                continue
            X_tr, X_te, y_tr, y_te = train_test_split(X_t, y_t, test_size=0.2, random_state=42)
            mdl = RandomForestRegressor(n_estimators=100, random_state=42)
            mdl.fit(X_tr, y_tr)
            self.mae_by_target[target] = mean_absolute_error(y_te, mdl.predict(X_te))
            self.models[target] = mdl

    # ── Prédiction pour un apprenant ─────────────────────────────────
    def predict(self, json_data: dict) -> dict:
        """
        Retourne un dict avec :
          - apprenant_nom (str)
          - predictions : liste de dicts {module_nom, module_numero, temps_predit, temps_standard, ecart}
          - total_predit (float)
          - total_standard (float)
          - difficultes : liste de str (critères en difficulté)
        """
        apprenant_info = json_data.get("apprenant", {})
        apprenant_nom  = f"{apprenant_info.get('prenom', '')} {apprenant_info.get('nom', '')}".strip()

        # Modules demandés dans le JSON
        json_module_keys = {
            normalize_key(item["module_nom"])
            for item in json_data.get("temps_standard", [])
            if item.get("module_nom")
        }
        module_numero_lookup: dict[str, int] = {}
        for item in json_data.get("temps_standard", []):
            k = normalize_key(str(item.get("module_nom", "")))
            if k not in module_numero_lookup:
                module_numero_lookup[k] = item.get("module_numero", 0)

        target_cols = [
            c for c in self._final_module_cols
            if normalize_key(_strip_duplicate_suffix(c)) in json_module_keys
        ] or list(self._final_module_cols)

        # Construire le vecteur de features depuis le JSON
        nouveau_data: dict[str, Optional[float]] = {col: None for col in self.all_feature_names}
        for item in json_data.get("resultats_psychotechnique", []):
            feat = _JSON_CRITERE_TO_FEATURE.get(normalize_key(item["critere"]))
            if feat and feat in nouveau_data:
                nouveau_data[feat] = float(item["score_obtenu"])
        for item in json_data.get("resultats_epf", []):
            ind_key = normalize_key(item["indicateur"])
            for feat in self.epf_features:
                parts = feat.split(" | ")
                if len(parts) == 3 and normalize_key(parts[2]) == ind_key:
                    nouveau_data[feat] = _epf_score(item)
                    break
        nouveau = pd.DataFrame([nouveau_data]).reindex(columns=self.all_feature_names).fillna(0)

        # Prédictions
        result_modules = []
        total_predit   = 0.0
        total_standard = 0.0
        for target in target_cols:
            if target not in self.models:
                continue
            pred  = float(self.models[target].predict(nouveau)[0])
            base  = _strip_duplicate_suffix(target)
            std_t = self._standard_time(target)
            ecart = f"{pred - std_t:+.2f}h" if std_t is not None else None
            result_modules.append({
                "module_nom":     base,
                "module_numero":  module_numero_lookup.get(normalize_key(base), 0),
                "temps_predit":   round(pred, 2),
                "temps_standard": round(std_t, 2) if std_t is not None else 0.0,
                "ecart":          ecart or "N/A",
            })
            total_predit += pred
            if std_t is not None:
                total_standard += std_t

        # Difficultés psychotechniques
        difficultes = []
        for item in json_data.get("resultats_psychotechnique", []):
            key = normalize_key(item["critere"])
            score = float(item["score_obtenu"])
            thresh = _JSON_DIFFICULTY_THRESHOLDS.get(key)
            if thresh:
                direction, limit = thresh
                if (direction == "haut" and score >= limit) or (direction == "bas" and score <= limit):
                    difficultes.append(f"{item['critere']} (score: {score:.0f}/10)")

        return {
            "apprenant_nom":  apprenant_nom,
            "predictions":    result_modules,
            "total_predit":   round(total_predit, 2),
            "total_standard": round(total_standard, 2),
            "difficultes":    difficultes,
        }

    # ── Helpers ──────────────────────────────────────────────────────
    def _site_for_centre(self, centre_str: str) -> Optional[str]:
        key = normalize_key(centre_str)
        for k, v in self._centre_to_site.items():
            if normalize_key(k) == key:
                return v
        return None

    def _standard_time(self, col: str) -> Optional[float]:
        for k in (normalize_key(_strip_duplicate_suffix(col)), normalize_key(col)):
            if k in self.standard_map:
                return self.standard_map[k][0]
        return None
