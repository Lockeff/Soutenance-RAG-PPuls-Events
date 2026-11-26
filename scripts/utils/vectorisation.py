"""Découper les descriptions, puis conserver un vecteur par chunk pour FAISS."""
import json
import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scripts.utils.config import CACHE_VECTEURS, FICHIER_ENV, MODELE_EMBEDDING
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DIMENSION = 1024
# Exemple du cours : caractères, pas tokens.
TAILLE_CHUNK = 600
CHEVAUCHEMENT_CHUNK = 100
STRATEGIE_VECTORISATION = "recursif-caracteres-600-100-un-vecteur-par-chunk-v1"


def preparer_chunks(evenements: pd.DataFrame) -> pd.DataFrame:
    """Conserver texte, positions et métadonnées de chaque chunk."""
    if evenements.empty:
        raise ValueError("Aucun événement à découper.")
    for champ in ("id", "description"):
        if not evenements[champ].map(
            lambda valeur: isinstance(valeur, str) and bool(valeur.strip())
        ).all():
            raise ValueError(f"{champ} doit contenir des textes non vides.")
    if not evenements["id"].is_unique:
        raise ValueError("Les identifiants des événements doivent être uniques.")
    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=TAILLE_CHUNK, chunk_overlap=CHEVAUCHEMENT_CHUNK,
        length_function=len, add_start_index=True, strip_whitespace=False,
    )
    lignes = []
    for evenement in evenements.to_dict(orient="records"):
        for numero, document in enumerate(decoupeur.create_documents([evenement["description"]])):
            debut = document.metadata["start_index"]
            texte = document.page_content
            if debut < 0 or evenement["description"][debut:debut + len(texte)] != texte:
                raise ValueError("Impossible de retrouver le chunk dans sa description.")
            lignes.append({
                **{cle: valeur for cle, valeur in evenement.items() if cle != "id"},
                "id_evenement": evenement["id"], "id_chunk": f"{evenement['id']}:{numero}",
                "numero_chunk": numero, "debut_caractere": debut,
                "fin_caractere": debut + len(texte), "texte_chunk": texte,
            })
    return pd.DataFrame(lignes)


def verifier_vecteurs(vecteurs: np.ndarray, nombre: int) -> None:
    if vecteurs.shape != (nombre, DIMENSION):
        raise ValueError(f"Forme des vecteurs incorrecte : {vecteurs.shape}.")
    if vecteurs.dtype != np.float32 or not np.isfinite(vecteurs).all():
        raise ValueError("Les vecteurs doivent contenir des float32 finis.")
    if (np.linalg.norm(vecteurs, axis=1) == 0).any():
        raise ValueError("Un vecteur est nul.")


def vectoriser_chunks(
    chunks: pd.DataFrame,
    fichier: str | Path = CACHE_VECTEURS,
    *, taille_lot: int = 64,
    embeddings: Embeddings | None = None,
) -> np.ndarray:
    """Un vecteur par ligne, sans moyenne. Métadonnées courantes dans chunks.

    Le cache associe les vecteurs aux identifiants des chunks, aux événements et
    aux textes exacts. Une sauvegarde absente ou différente entraîne le recalcul
    de tous les chunks. embeddings permet les tests sans réseau ni clé Mistral.
    """
    if chunks.empty:
        raise ValueError("Aucun chunk à vectoriser.")
    if type(taille_lot) is not int or taille_lot < 1:
        raise ValueError("taille_lot doit être un entier strictement positif.")
    for champ in ("id_chunk", "id_evenement", "texte_chunk"):
        if not chunks[champ].map(
            lambda valeur: isinstance(valeur, str) and bool(valeur.strip())
        ).all():
            raise ValueError(f"{champ} doit contenir des textes non vides.")
    if not chunks["id_chunk"].is_unique:
        raise ValueError("Les identifiants des chunks doivent être uniques.")
    if chunks["texte_chunk"].str.len().gt(TAILLE_CHUNK).any():
        raise ValueError("Un chunk dépasse la taille prévue ; refaire le découpage.")
    ids = chunks["id_chunk"].to_numpy(dtype=str)
    ids_evenements = chunks["id_evenement"].to_numpy(dtype=str)
    textes = chunks["texte_chunk"].tolist()
    chemin = Path(fichier)
    if chemin.exists():
        with np.load(chemin, allow_pickle=False) as archive:
            champs = {"modele", "strategie", "ids_chunks", "ids_evenements", "textes", "vecteurs"}
            different = (
                not champs.issubset(archive.files)
                or archive["modele"].item() != MODELE_EMBEDDING
                or archive["strategie"].item() != STRATEGIE_VECTORISATION
                or not np.array_equal(archive["ids_chunks"], ids)
                or not np.array_equal(archive["ids_evenements"], ids_evenements)
                or json.loads(archive["textes"].item()) != textes
            )
            if not different:
                vecteurs = archive["vecteurs"]
        if not different:
            verifier_vecteurs(vecteurs, len(ids))
            print(f"{len(ids)} vecteurs de chunks rechargés, sans appel Mistral.")
            return vecteurs
        print("Sauvegarde différente : recalcul automatique de tous les chunks avec Mistral.")
    else:
        print("Sauvegarde absente : calcul des vecteurs de tous les chunks avec Mistral.")
    if embeddings is None:
        load_dotenv(FICHIER_ENV, override=True)
        if not os.getenv("MISTRAL_API_KEY", "").strip():
            raise ValueError("Renseigner MISTRAL_API_KEY dans .env avant la vectorisation.")
        from langchain_mistralai import MistralAIEmbeddings
        embeddings = MistralAIEmbeddings(model=MODELE_EMBEDDING)
    vecteurs = np.empty((len(textes), DIMENSION), dtype=np.float32)
    for debut in range(0, len(textes), taille_lot):
        textes_lot = textes[debut:debut + taille_lot]
        try:
            lot = np.asarray(embeddings.embed_documents(textes_lot), dtype=np.float32)
        except httpx.HTTPStatusError as erreur:
            detail = erreur.response.text.strip() or "Réponse sans détail."
            raise httpx.HTTPStatusError(
                f"Mistral HTTP {erreur.response.status_code} pendant la vectorisation "
                f"des chunks {ids[debut:debut + len(textes_lot)].tolist()} "
                f"(positions des chunks {debut} à {debut + len(textes_lot) - 1}, "
                f"longueurs en caractères : {[len(texte) for texte in textes_lot]}). "
                f"Détail API : {detail}", request=erreur.request, response=erreur.response,
            ) from erreur
        verifier_vecteurs(lot, len(textes_lot))
        vecteurs[debut:debut + len(textes_lot)] = lot
    verifier_vecteurs(vecteurs, len(ids))
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    try:
        with temporaire.open("wb") as sortie:
            np.savez_compressed(
                sortie, vecteurs=vecteurs, ids_chunks=ids, ids_evenements=ids_evenements,
                textes=json.dumps(textes, ensure_ascii=False),
                modele=MODELE_EMBEDDING, strategie=STRATEGIE_VECTORISATION,
            )
        temporaire.replace(chemin)
    finally:
        temporaire.unlink(missing_ok=True)
    print(f"{len(ids)} chunks vectorisés et enregistrés dans {chemin}.")
    return vecteurs
