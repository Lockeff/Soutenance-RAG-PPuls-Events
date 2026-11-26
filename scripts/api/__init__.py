"""API locale : uvicorn scripts.api:app --host 127.0.0.1 --port 8000."""
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal

import httpx
import streamlit as st
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from scripts.service_rag import ServiceRAG
from scripts.utils.config import RACINE


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: str = Field(min_length=1, max_length=4000, description='Question sur les événements culturels.')

    @field_validator('question')
    @classmethod
    def verifier_question(cls, valeur):
        if not valeur.strip():
            raise ValueError('La question ne doit pas être vide.')
        return valeur.strip()


class Reponse(BaseModel):
    statut: Literal['recommandation', 'precision', 'aucun_resultat', 'hors_perimetre', 'catalogue']
    reponse: str
    sources: list[dict]
    modele: str
    temps_ms: dict[str, float] = Field(default_factory=dict)


class Metadonnees(BaseModel):
    source: str
    region: str
    chunks: int
    dimension: int
    embedding: str
    modele: str


def creer_api(service=None, interface=None):
    service = service or ServiceRAG()

    @asynccontextmanager
    async def duree_vie(app):
        try:
            service.charger()
        except (OSError, ValueError):
            pass  # /docs reste accessible ; les routes signalent l'indisponibilité.
        async with AsyncExitStack() as cycle:
            if interface is not None:
                await cycle.enter_async_context(interface.lifespan()(app))
            yield

    app = FastAPI(title='Puls-Events', version='0.1.0', lifespan=duree_vie,
                  description='POC local sans historique. Lancer uniquement sur 127.0.0.1.')

    def executer(action):
        try:
            return action()
        except httpx.HTTPStatusError as erreur:
            code = 429 if erreur.response.status_code == 429 else 502
            raise HTTPException(code, 'Service Mistral indisponible ou accès refusé.') from None
        except httpx.TimeoutException:
            raise HTTPException(504, 'Délai Mistral dépassé.') from None
        except RuntimeError as erreur:
            code = 429 if '429' in str(erreur) else 503
            raise HTTPException(code, 'Service RAG indisponible. Vérifier les quotas et la configuration locale.') from None
        except Exception:
            # Ne jamais exposer une erreur fournisseur ou un chemin contenant des secrets.
            raise HTTPException(503, 'Service RAG indisponible. Vérifier l’index et la configuration locale.') from None

    @app.post('/ask', response_model=Reponse, summary='Poser une question au chatbot')
    def demander(entree: Question):
        """Reçoit une question JSON ; renvoie la réponse, le statut et les sources.

        Réutilise FAISS en mémoire. Une demande du catalogue complet est traitée localement.
        """
        return executer(lambda: service.repondre(entree.question))

    @app.post('/rebuild', summary='Reconstruire et recharger la base vectorielle')
    def reconstruire():
        """Sans corps JSON. Télécharge un nouvel export OpenAgenda et reconstruit FAISS.

        Le cache est réutilisé si le corpus correspond. Un changement peut entraîner un recalcul payant.
        À réserver au poste local ; ajouter une authentification avant toute exposition publique.
        """
        return executer(service.reconstruire)

    @app.get('/health', summary="Vérifier la disponibilité de l'index", responses={503: {"description": "Index indisponible"}})
    def sante():
        """Renvoie 200 quand l'index est chargé en mémoire. Aucun appel à Mistral."""
        if service.bot is None:
            raise HTTPException(503, "Index indisponible. Utiliser /rebuild.")
        return {"statut": "pret"}

    @app.get('/metadata', response_model=Metadonnees, summary="Décrire la base vectorielle chargée")
    def metadata():
        """Renvoie la source, la région, le nombre de passages, la dimension et les modèles."""
        return executer(service.metadata)

    if interface is not None:
        app.mount('/', interface)

    return app


app = creer_api(interface=st.App(RACINE / 'scripts/MistralChat.py'))
