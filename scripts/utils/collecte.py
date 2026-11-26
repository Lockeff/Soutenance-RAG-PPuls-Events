"""Sauvegarder et recharger la collecte OpenAgenda dans un CSV local."""

import json
from pathlib import Path

import pandas as pd

FICHIER_COLLECTE = Path("data/collecte_evenements.csv")
CHAMPS_JSON = ("timings", "keywords_fr", "status")


def sauvegarder_collecte(
    evenements: pd.DataFrame, fichier: str | Path = FICHIER_COLLECTE,
) -> None:
    """Conserver les listes et objets en JSON, sans modifier le tableau en mémoire."""
    copie = evenements.copy()

    def encoder(valeur):
        if isinstance(valeur, str):
            valeur = json.loads(valeur) if valeur else None
        elif not isinstance(valeur, (list, dict)) and pd.isna(valeur):
            valeur = None
        return json.dumps(valeur, ensure_ascii=False, allow_nan=False)

    for champ in CHAMPS_JSON:
        if champ in copie:
            copie[champ] = copie[champ].map(encoder)

    chemin = Path(fichier)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".csv.tmp")
    try:
        # UTF-8 avec BOM : accents lisibles aussi à l'ouverture dans Excel.
        copie.to_csv(temporaire, index=False, encoding="utf-8-sig")
        temporaire.replace(chemin)
    finally:
        temporaire.unlink(missing_ok=True)


def charger_collecte(fichier: str | Path = FICHIER_COLLECTE) -> pd.DataFrame:
    """Recharger sans réseau, en préservant les identifiants et les textes « NA »."""
    evenements = pd.read_csv(fichier, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for champ in CHAMPS_JSON:
        if champ in evenements:
            evenements[champ] = evenements[champ].map(
                lambda valeur: json.loads(valeur) if valeur else None
            )
    return evenements
