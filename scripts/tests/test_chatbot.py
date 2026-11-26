"""Tests techniques du chatbot avec modèle et embeddings simulés."""
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from scripts.chatbot import ChatbotEvenements, ReponseGeneree, seances_disponibles, selectionner_seances, delai_429
from scripts.utils.vector_store import construire_index
from scripts.utils.vectorisation import DIMENSION, preparer_chunks


class EmbeddingsTest(Embeddings):
    def embed_documents(self, texts):
        raise AssertionError('Aucune vectorisation de documents attendue.')

    def embed_query(self, text):
        return [1.] + [0.] * (DIMENSION - 1)


class ChatbotTests(unittest.TestCase):
    def setUp(self):
        self.maintenant = pd.Timestamp('2026-11-05T12:00:00+01:00')
        evenements = pd.DataFrame([
            {'id':'ancien','description':'Jazz passé','titre':'Concert passé','ville':'Paris',
             'seances':[{'begin':'2026-10-01T18:00:00Z','end':'2026-10-01T20:00:00Z'}]},
            {'id':'jazz','description':'Jazz en quartet, entrée gratuite.','titre':'Jazz gratuit',
             'ville':'Paris','lieu':'Salle A','conditions':'Gratuit','url_source':'https://example.org/jazz',
             'seances':[{'begin':'2026-11-08T18:00:00Z','end':'2026-11-08T20:00:00Z'}]},
        ]).fillna('')
        chunks = preparer_chunks(evenements)
        vecteurs = np.zeros((len(chunks),DIMENSION),dtype=np.float32); vecteurs[:,0]=1
        self.base = construire_index(chunks,vecteurs,evenements.id,EmbeddingsTest())
        self.prompts=[]
        def generer(prompt):
            self.prompts.append(prompt)
            return ReponseGeneree(statut='recommandation',reponse='Jazz gratuit à Paris.',ids_evenements=['jazz'])
        self.generateur=RunnableLambda(generer)
        self.bot=ChatbotEvenements(self.base,generateur=self.generateur,horloge=lambda:self.maintenant)

    def test_reponse_sources_et_filtre_evenements_passes(self):
        resultat=self.bot.repondre('Un concert gratuit à Paris ?')
        self.assertEqual([e['id_evenement'] for e in resultat['contexte']],['jazz'])
        self.assertEqual(resultat['sources'][0]['url_source'],'https://example.org/jazz')
        self.assertIn('2026-11-08T19:00:00+01:00',self.prompts[0].to_string())
        self.assertIn('entrée gratuite',self.prompts[0].to_string())

    def test_absence_historique(self):
        self.bot.repondre('Question numéro un')
        self.bot.repondre('Question numéro deux')
        self.assertNotIn('Question numéro un',self.prompts[-1].to_string())
        self.assertEqual(len(self.prompts[-1].to_messages()),2)

    def test_contexte_compact_et_sources_preservees(self):
        document = next(d for d in self.base.docstore._dict.values()
                        if d.metadata['id_evenement'] == 'jazz')
        with patch.object(self.base, 'similarity_search_with_score_by_vector', return_value=[(document, 0.0)] * 4):
            resultat = self.bot.repondre('Jazz ?')
        self.assertEqual(len(resultat['contexte'][0]['passages']), 2)
        prompt = self.prompts[-1].to_string()
        self.assertNotIn('https://example.org/jazz', prompt)
        self.assertNotIn('id_chunk', prompt)
        self.assertEqual(resultat['sources'][0]['url_source'], 'https://example.org/jazz')

    def test_recherche_et_catalogue_avec_plus_de_vingt_evenements(self):
        dates = [{'begin': '2026-11-08T18:00:00Z', 'end': '2026-11-08T20:00:00Z'}]
        evenements = pd.DataFrame([
            {'id': identifiant, 'titre': identifiant, 'description': 'Concert de jazz.',
             'seances': dates}
            for identifiant in ['jazz', *(f'concert-{i}' for i in range(24))]
        ])
        chunks = preparer_chunks(evenements)
        vecteurs = np.zeros((len(chunks), DIMENSION), dtype=np.float32)
        vecteurs[:, 0] = 1.0
        base = construire_index(chunks, vecteurs, evenements.id, EmbeddingsTest())
        bot = ChatbotEvenements(base, generateur=self.generateur, horloge=lambda: self.maintenant)
        contexte = bot.repondre('Un concert de jazz ?')['contexte']
        self.assertEqual({fiche['id_evenement'] for fiche in contexte}, set(evenements.id))

        with patch.object(base.embeddings, 'embed_query', side_effect=AssertionError('Appel superflu')):
            catalogue = bot.repondre('Peux-tu me donner tous les événements ?')
        self.assertEqual(catalogue['statut'], 'catalogue')
        self.assertEqual({fiche['id_evenement'] for fiche in catalogue['sources']}, set(evenements.id))
        self.assertEqual(catalogue['temps_ms']['generation_ms'], 0)
        self.assertEqual(len(self.prompts), 1)

    def test_selection_seances_selon_demande(self):
        seances = [{'debut': f'2026-11-{jour:02d}T18:00:00+01:00',
                    'fin': f'2026-11-{jour:02d}T20:00:00+01:00'}
                   for jour in range(5, 15)]
        for question, jours in [('demain', [6]), ("aujourd’hui", [5]),
                                ('ce week-end', [7, 8]), ('le 2026-11-12', [12]),
                                ('Jazz ?', [5, 6, 7])]:
            with self.subTest(question=question):
                selection, autres = selectionner_seances(seances, question, self.maintenant)
                self.assertEqual([pd.Timestamp(s['debut']).day for s in selection], jours)
                self.assertEqual(autres, question == 'Jazz ?')
        selection, _ = selectionner_seances(seances, '2026-12-01', self.maintenant)
        self.assertEqual(selection, [])

    def test_question_vide_avant_recherche(self):
        with patch.object(self.base, 'similarity_search_with_score_by_vector') as recherche:
            for question in ['', '   ',None,42]:
                with self.assertRaises(ValueError): self.bot.repondre(question)
            recherche.assert_not_called()

    def test_aucun_candidat_sans_generation(self):
        self.bot.horloge=lambda:pd.Timestamp('2030-01-01',tz='UTC')
        r=self.bot.repondre('Jazz ?')
        self.assertEqual(r['statut'],'aucun_resultat')
        self.assertEqual(self.prompts,[])

    def test_reference_inventee_refusee(self):
        self.bot.generateur=RunnableLambda(lambda p: ReponseGeneree(
            statut='recommandation',reponse='Inventé',ids_evenements=['inconnu']))
        with self.assertRaisesRegex(ValueError,'absent du contexte'): self.bot.repondre('Jazz ?')

    def test_recommandation_sans_source_refusee(self):
        self.bot.generateur=RunnableLambda(lambda p: ReponseGeneree(
            statut='recommandation',reponse='Inventé',ids_evenements=[]))
        with self.assertRaisesRegex(ValueError,'incohérentes'): self.bot.repondre('Jazz ?')

    def test_precision_hors_sujet_et_absence_resultat_sans_sources(self):
        for statut in ['precision','hors_perimetre','aucun_resultat']:
            self.bot.generateur=RunnableLambda(lambda p: ReponseGeneree(
                statut=statut,reponse='Information insuffisante.',ids_evenements=[]))
            self.assertEqual(self.bot.repondre('Demande')['sources'],[])

    def test_erreur_generation_propagee_sans_fausse_reponse(self):
        def echec(p): raise RuntimeError('Service indisponible')
        self.bot.generateur=RunnableLambda(echec)
        with self.assertRaises(RuntimeError): self.bot.repondre('Jazz ?')

    def test_dates_invalides_et_seance_en_cours(self):
        seances=[{'begin':'invalide','end':'2026-12-01'},
                 {'begin':'2026-11-05T10:00:00Z','end':'2026-11-05T12:00:00Z'},
                 {'begin':'2026-11-08T12:00:00Z','end':'2026-11-07T12:00:00Z'}]
        self.assertEqual(len(seances_disponibles({'seances':seances},self.maintenant)),1)

    def test_limite_429_arret_apres_trois_tentatives(self):
        requete=httpx.Request('POST','https://api.mistral.ai/v1/chat/completions')
        reponse=httpx.Response(429,request=requete)
        appels=[]
        def limite(prompt):
            appels.append(prompt)
            raise httpx.HTTPStatusError('Limite',request=requete,response=reponse)
        self.bot.generateur=RunnableLambda(limite)
        with patch('scripts.chatbot.time.sleep') as attente:
            with self.assertRaisesRegex(RuntimeError,'429'): self.bot.repondre('Jazz ?')
        self.assertEqual(len(appels),3)
        self.assertEqual([a.args[0] for a in attente.call_args_list],[60,60])

    def test_retry_after_et_detail_api(self):
        for valeur, attendu in [('42', 42), ('invalide', 60), ('nan', 60)]:
            self.assertEqual(delai_429(httpx.Response(429, headers={'Retry-After': valeur})), attendu)
        requete = httpx.Request('POST', 'https://api.mistral.ai/v1/chat/completions')
        reponse = httpx.Response(429, request=requete, text='Rate limit exceeded',
                                 headers={'Retry-After': '180', 'x-request-id': 'test-id'})
        def limite(prompt):
            raise httpx.HTTPStatusError('Limite', request=requete, response=reponse)
        self.bot.generateur = RunnableLambda(limite)
        with patch('scripts.chatbot.time.sleep') as attente:
            with self.assertRaisesRegex(RuntimeError, 'Rate limit exceeded.*test-id'):
                self.bot.repondre('Jazz ?')
            attente.assert_not_called()

    def test_reprise_apres_limite_temporaire(self):
        requete=httpx.Request('POST','https://api.mistral.ai/v1/chat/completions')
        appels=[]
        def generer(prompt):
            appels.append(prompt)
            if len(appels)==1:
                raise httpx.HTTPStatusError('Limite',request=requete,
                    response=httpx.Response(429,request=requete))
            return ReponseGeneree(statut='recommandation',reponse='Jazz gratuit.',ids_evenements=['jazz'])
        self.bot.generateur=RunnableLambda(generer)
        with patch('scripts.chatbot.time.sleep'):
            self.assertEqual(self.bot.repondre('Jazz ?')['sources'][0]['id_evenement'],'jazz')
        self.assertEqual(len(appels),2)


if __name__=='__main__': unittest.main()
