"""Index FAISS exact, textes et métadonnées, avec recherche via LangChain."""
import hashlib
import json
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scripts.utils.config import DOSSIER_INDEX, FICHIER_ENV
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_mistralai import MistralAIEmbeddings

from scripts.utils.vectorisation import DIMENSION, MODELE_EMBEDDING, verifier_vecteurs

class EmbeddingsRecherche(Embeddings):
    """Initialiser Mistral uniquement lorsqu'une question doit être vectorisée."""
    def __init__(self):
        self.modele = None

    def embed_documents(self, texts):
        if self.modele is None:
            load_dotenv(FICHIER_ENV, override=True)
            if not os.getenv('MISTRAL_API_KEY', '').strip():
                raise ValueError('Renseigner MISTRAL_API_KEY dans .env pour rechercher par texte.')
            self.modele = MistralAIEmbeddings(model=MODELE_EMBEDDING)
        return self.modele.embed_documents(texts)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def valeur_json(valeur):
    """Dates ISO, valeurs absentes nulles et listes conservées dans le JSON."""
    if isinstance(valeur, dict):
        return {cle: valeur_json(v) for cle, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [valeur_json(v) for v in valeur]
    if valeur is None or pd.isna(valeur):
        return None
    if isinstance(valeur, pd.Timestamp):
        return valeur.isoformat()
    if isinstance(valeur, np.generic):
        return valeur.item()
    return valeur


def construire_index(chunks, vecteurs, ids_evenements, embeddings=None):
    """Indexer les vecteurs existants sans appeler le modèle d'embedding."""
    verifier_vecteurs(vecteurs, len(chunks))
    if chunks.empty or not chunks['id_chunk'].is_unique:
        raise ValueError('Les chunks doivent être non vides avec des identifiants uniques.')
    if set(chunks['id_evenement']) != set(ids_evenements):
        raise ValueError('La couverture des événements est incomplète ou incohérente.')
    if not chunks['texte_chunk'].map(lambda t: isinstance(t, str) and bool(t.strip())).all():
        raise ValueError('Un texte de chunk est vide ou invalide.')
    documents = {}
    correspondance = {}
    for position, ligne in enumerate(chunks.to_dict(orient='records')):
        identifiant = ligne['id_chunk']
        if not isinstance(identifiant, str) or not identifiant:
            raise ValueError('Un identifiant de chunk est invalide.')
        documents[identifiant] = Document(
            id=identifiant, page_content=ligne['texte_chunk'],
            metadata=valeur_json({k: v for k, v in ligne.items() if k != 'texte_chunk'}),
        )
        correspondance[position] = identifiant
    normalises = np.array(vecteurs, dtype=np.float32, order='C', copy=True)
    faiss.normalize_L2(normalises)
    index = faiss.IndexFlatL2(DIMENSION)
    index.add(normalises)
    return FAISS(embeddings or EmbeddingsRecherche(), index,
                 InMemoryDocstore(documents), correspondance, normalize_L2=True)


def verifier_couverture(base, chunks, ids_evenements):
    if base.index.ntotal != len(chunks) or base.index.d != DIMENSION:
        raise ValueError('Le nombre de vecteurs ou leur dimension est incorrect.')
    if len(base.index_to_docstore_id) != len(chunks):
        raise ValueError('La correspondance des documents est incomplète.')
    retrouves = set()
    for position, ligne in enumerate(chunks.to_dict(orient='records')):
        identifiant = base.index_to_docstore_id.get(position)
        document = base.docstore.search(identifiant)
        attendu = valeur_json({k: v for k, v in ligne.items() if k != 'texte_chunk'})
        if (identifiant != ligne['id_chunk'] or not isinstance(document, Document)
                or document.page_content != ligne['texte_chunk'] or document.metadata != attendu):
            raise ValueError('Un texte, des métadonnées ou une association de chunk diffèrent.')
        retrouves.add(document.metadata['id_evenement'])
    if retrouves != set(ids_evenements):
        raise ValueError('Tous les événements attendus ne sont pas indexés.')


def sauvegarder_index(base, dossier=DOSSIER_INDEX):
    """Fichier FAISS natif et JSON lisible ; aucun objet pickle."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    binaire = faiss.serialize_index(base.index).tobytes()
    documents = []
    for position in range(base.index.ntotal):
        identifiant = base.index_to_docstore_id[position]
        document = base.docstore.search(identifiant)
        documents.append({'id': identifiant, 'texte': document.page_content,
                          'metadata': document.metadata})
    contenu = {'version': 1, 'modele': MODELE_EMBEDDING, 'dimension': DIMENSION,
               'metrique': 'L2_normalise', 'sha256': hashlib.sha256(binaire).hexdigest(),
               'documents': documents}
    index_tmp = dossier / 'index.faiss.tmp'
    json_tmp = dossier / 'documents.json.tmp'
    try:
        index_tmp.write_bytes(binaire)
        json_tmp.write_text(json.dumps(contenu, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        index_tmp.replace(dossier / 'index.faiss')
        json_tmp.replace(dossier / 'documents.json')
    finally:
        index_tmp.unlink(missing_ok=True)
        json_tmp.unlink(missing_ok=True)


def charger_index(dossier=DOSSIER_INDEX, embeddings=None):
    dossier = Path(dossier)
    contenu = json.loads((dossier / 'documents.json').read_text(encoding='utf-8'))
    binaire = (dossier / 'index.faiss').read_bytes()
    if (contenu['version'] != 1 or contenu['modele'] != MODELE_EMBEDDING
            or contenu['dimension'] != DIMENSION or contenu['metrique'] != 'L2_normalise'
            or hashlib.sha256(binaire).hexdigest() != contenu['sha256']):
        raise ValueError('Sauvegarde FAISS incompatible ou fichiers désynchronisés.')
    index = faiss.deserialize_index(np.frombuffer(binaire, dtype=np.uint8).copy())
    lignes = contenu['documents']
    ids = [ligne['id'] for ligne in lignes]
    if (not isinstance(index, faiss.IndexFlatL2) or index.d != DIMENSION
            or index.ntotal != len(lignes) or len(set(ids)) != len(ids)):
        raise ValueError('Index et documents incohérents.')
    documents = {ligne['id']: Document(id=ligne['id'], page_content=ligne['texte'],
                                      metadata=ligne['metadata']) for ligne in lignes}
    return FAISS(embeddings or EmbeddingsRecherche(), index, InMemoryDocstore(documents),
                 dict(enumerate(ids)), normalize_L2=True)


def rechercher(base, *, question=None, vecteur=None, k=5):
    """Retourner les chunks classés par cosinus, avec toutes leurs métadonnées."""
    if type(k) is not int or k < 1:
        raise ValueError('k doit être un entier strictement positif.')
    if (question is None) == (vecteur is None):
        raise ValueError('Fournir soit une question, soit un vecteur.')
    if question is not None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError('La question doit contenir du texte.')
        vecteur = base.embeddings.embed_query(question)
    vecteur = np.asarray(vecteur, dtype=np.float32)
    verifier_vecteurs(vecteur.reshape(1, -1), 1)
    resultats = base.similarity_search_with_score_by_vector(vecteur.tolist(), k=k)
    return pd.DataFrame([
        {**document.metadata, 'texte_chunk': document.page_content,
         'similarite_cosinus': float(np.clip(1 - distance / 2, -1, 1))}
        for document, distance in resultats
    ])
