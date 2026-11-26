"""Emplacements et modèles partagés par le notebook, l'API et l'indexeur."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
FICHIER_ENV = RACINE / ".env"
DOSSIER_INDEX = Path("data/index_faiss")
CACHE_VECTEURS = Path("data/vecteurs_chunks.npz")
MODELE_EMBEDDING = "mistral-embed"
MODELE_GENERATION = "mistral-small-2603"
