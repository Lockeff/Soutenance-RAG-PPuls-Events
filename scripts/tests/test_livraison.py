"""Contrats de livraison vérifiables sans OpenAgenda ni Mistral."""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from scripts.api import creer_api
from scripts.chatbot import ReponseGeneree
from scripts.service_rag import ServiceRAG
from scripts.utils.vectorisation import DIMENSION
from scripts.utils.data_loader import preparer_evenements


class LivraisonTests(unittest.TestCase):
    def test_demarrage_sans_index_rebuild_puis_question(self):
        from scripts.tests.test_preparation_vectorisation import PreparationTests
        contexte = PreparationTests().preparer()
        df = preparer_evenements(contexte['df_brut'])
        vecteur = np.ones(DIMENSION).tolist()
        with tempfile.TemporaryDirectory() as dossier:
            service = ServiceRAG(Path(dossier)/'index', Path(dossier)/'cache.npz')
            with TestClient(creer_api(service)) as client, \
                    patch('scripts.service_rag.telecharger_evenements', return_value=df) as source, \
                    patch.dict(os.environ, {'MISTRAL_API_KEY':'simulation'}), \
                    patch('scripts.utils.vectorisation.load_dotenv'), \
                    patch('langchain_mistralai.MistralAIEmbeddings') as modele:
                modele.return_value.embed_documents.side_effect = lambda textes: [vecteur] * len(textes)
                self.assertEqual(client.get('/health').status_code, 503)
                self.assertEqual(client.get('/metadata').status_code, 503)
                for i in range(2):
                    self.assertEqual(client.post('/rebuild').status_code, 200)
                self.assertEqual(source.call_count, 2)
                self.assertEqual(client.get('/health').json(), {'statut': 'pret'})
                self.assertEqual(client.get('/metadata').json()['chunks'], service.bot.base.index.ntotal)
                service.bot.generateur = RunnableLambda(lambda _: ReponseGeneree(
                    statut='precision', reponse='Quelle ville ?', ids_evenements=[]))
                with patch.object(service.bot.base.embeddings, 'embed_query', return_value=vecteur):
                    r = client.post('/ask', json={'question': 'Du jazz ?'})
                self.assertEqual(r.status_code, 200)
                durees = r.json()['temps_ms']
                self.assertEqual(set(durees), {'embedding_ms','faiss_filtre_ms','generation_ms','total_ms'})
                self.assertGreaterEqual(durees['total_ms'], durees['faiss_filtre_ms'])

    def test_ragas_collections_et_echec_partiel(self):
        os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
        from ragas.metrics.result import MetricResult
        from scripts import juge_ragas as juge
        ligne = dict(response='Réponse', reference='Référence', retrieved_contexts=['Fiche'], user_input='Question')
        with patch.dict(os.environ, {'MISTRAL_API_KEY':'simulation'}), \
                patch('scripts.juge_ragas.MistralAIEmbeddings'), \
                patch.object(juge.Faithfulness, 'ascore', AsyncMock(side_effect=ValueError())), \
                patch.object(juge.ContextRecall, 'ascore', AsyncMock(return_value=MetricResult(value=.75))), \
                patch.object(juge.AnswerRelevancy, 'ascore', AsyncMock(return_value=MetricResult(value=.85))), \
                patch.object(juge.FactualCorrectness, 'ascore', AsyncMock(return_value=MetricResult(value=.9))):
            resultat, = asyncio.run(juge.mesurer([ligne]))
        self.assertEqual(resultat['erreurs_metriques'], {'faithfulness':'ValueError'})
        self.assertIsNone(resultat['scores']['faithfulness'])
        self.assertEqual(resultat['scores']['context_recall'], .75)
