"""Reconstruction réelle sur corpus artificiel et cache local, sans réseau."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.service_rag import ServiceRAG
from scripts.utils.vectorisation import DIMENSION, preparer_chunks, vectoriser_chunks
from scripts.utils.vector_store import construire_index, sauvegarder_index, charger_index


class ServiceTests(unittest.TestCase):
    def test_reconstruction_cache_et_echec(self):
        df = pd.DataFrame([dict(id='1', description='Un concert de jazz.', titre='Jazz', seances=[])])
        chunks = preparer_chunks(df)
        class Embeddings:
            def embed_documents(self, textes):
                return np.ones((len(textes), DIMENSION), dtype=np.float32).tolist()
        with tempfile.TemporaryDirectory() as tmp:
            dossier, cache = Path(tmp)/'index', Path(tmp)/'cache.npz'
            vecteurs = vectoriser_chunks(chunks, cache, embeddings=Embeddings())
            sauvegarder_index(construire_index(chunks, vecteurs, df.id), dossier)
            service = ServiceRAG(dossier, cache)
            source = self.enterContext(patch('scripts.service_rag.telecharger_evenements', return_value=df))
            with patch('langchain_mistralai.MistralAIEmbeddings', side_effect=AssertionError('API interdite')):
                self.assertEqual(service.reconstruire(), {'evenements': 1, 'chunks': 1})
            self.assertEqual(charger_index(dossier).index.ntotal, 1)
            bot = service.bot
            fichiers = {p.name: p.read_bytes() for p in dossier.iterdir()}
            with patch('scripts.service_rag.vectoriser_chunks', side_effect=RuntimeError('échec')):
                with self.assertRaises(RuntimeError): service.reconstruire()
            self.assertEqual(source.call_count, 2)
            self.assertIs(service.bot, bot)
            self.assertEqual(fichiers, {p.name: p.read_bytes() for p in dossier.iterdir()})
