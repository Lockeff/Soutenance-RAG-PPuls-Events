"""Service partagé par l'API : chatbot chargé une fois et reconstruction locale."""
from pathlib import Path
from threading import Lock
from tempfile import TemporaryDirectory

from scripts.utils.data_loader import telecharger_evenements

from scripts.chatbot import ChatbotEvenements
from scripts.utils.vector_store import charger_index, construire_index, sauvegarder_index, verifier_couverture
from scripts.utils.vectorisation import preparer_chunks, vectoriser_chunks

from scripts.utils.config import CACHE_VECTEURS, DOSSIER_INDEX, MODELE_EMBEDDING, RACINE


class ServiceRAG:
    def __init__(self, dossier=None, cache=None):
        self.dossier = Path(dossier or RACINE / DOSSIER_INDEX)
        self.cache = Path(cache or RACINE / CACHE_VECTEURS)
        self.verrou = Lock()
        self.bot = None

    def charger(self):
        self.bot = ChatbotEvenements(base=charger_index(self.dossier))

    def metadata(self):
        with self.verrou:
            if self.bot is None:
                raise ValueError("Index indisponible.")
            index = self.bot.base.index
            return dict(source="OpenAgenda", region="Île-de-France", chunks=index.ntotal,
                        dimension=index.d, embedding=MODELE_EMBEDDING, modele=self.bot.modele)

    def repondre(self, question):
        with self.verrou:
            if self.bot is None:
                self.charger()
            return self.bot.repondre(question)

    def reconstruire(self):
        """Télécharger OpenAgenda à chaque reconstruction, même si une sauvegarde existe."""
        with self.verrou:
            df = telecharger_evenements()
            self.dossier.mkdir(parents=True, exist_ok=True)
            chunks = preparer_chunks(df)
            vecteurs = vectoriser_chunks(chunks, self.cache)
            base = construire_index(chunks, vecteurs, df.id)
            verifier_couverture(base, chunks, df.id)
            # Vérifier la sauvegarde avant de remplacer les fichiers utilisés.
            with TemporaryDirectory(dir=self.dossier.parent) as temporaire:
                sauvegarder_index(base, temporaire)
                charger_index(temporaire)
                anciens = {nom: ((self.dossier / nom).read_bytes() if (self.dossier / nom).exists() else None)
                           for nom in ('index.faiss', 'documents.json')}
                try:
                    for nom in anciens:
                        (Path(temporaire) / nom).replace(self.dossier / nom)
                except Exception:
                    for nom, contenu in anciens.items():
                        if contenu is None:
                            (self.dossier / nom).unlink(missing_ok=True)
                        else:
                            (self.dossier / nom).write_bytes(contenu)
                    raise
            self.bot = ChatbotEvenements(base=base)
            return {'evenements': len(df), 'chunks': len(chunks)}
