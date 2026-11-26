"""Tests FAISS réels sur vecteurs artificiels, sans réseau."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.embeddings import Embeddings
from scripts.utils.vector_store import construire_index, sauvegarder_index, charger_index, rechercher, verifier_couverture
from scripts.utils.vectorisation import DIMENSION, preparer_chunks


class ModeleTest(Embeddings):
    def embed_documents(self, texts):
        raise AssertionError('Les documents ne doivent pas être revectorisés.')

    def embed_query(self, text):
        return [1.0] + [0.0] * (DIMENSION - 1)


class IndexationTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame({'id':['a','b','c'], 'description':['Jazz','Danse','Peinture'],
            'ville':['Paris']*3, 'date_mise_a_jour':[pd.Timestamp('2026-11-05',tz='UTC')]*3,
            'seances':[[{'begin':pd.Timestamp('2026-11-06',tz='UTC')}]]*3, 'statut':[pd.NA]*3})
        self.chunks=preparer_chunks(self.events)
        self.v=np.zeros((3,DIMENSION),dtype=np.float32)
        self.v[0,0]=2; self.v[1,:2]=[1,1]; self.v[2,1]=3
        self.base=construire_index(self.chunks,self.v,self.events.id,ModeleTest())

    def test_classement_cosinus_exact_sans_modifier_vecteurs(self):
        r=rechercher(self.base,vecteur=self.v[0],k=3)
        self.assertEqual(r.id_evenement.tolist(),['a','b','c'])
        np.testing.assert_allclose(r.similarite_cosinus,[1,1/np.sqrt(2),0],atol=1e-6)
        self.assertEqual(self.v[0,0],2)
        verifier_couverture(self.base,self.chunks,self.events.id)

    def test_question_vectorisee_et_k_superieur_au_corpus(self):
        r=rechercher(self.base,question='Jazz',k=20)
        self.assertEqual(len(r),3)
        self.assertEqual(r.id_evenement.iloc[0],'a')

    def test_persistance_textes_dates_seances_et_scores(self):
        with tempfile.TemporaryDirectory() as d:
            sauvegarder_index(self.base,d)
            autre=charger_index(d,ModeleTest())
            verifier_couverture(autre,self.chunks,self.events.id)
            pd.testing.assert_frame_equal(rechercher(self.base,vecteur=self.v[0]),rechercher(autre,vecteur=self.v[0]))
            doc=autre.docstore.search('a:0')
            self.assertEqual(doc.metadata['date_mise_a_jour'],'2026-11-05T00:00:00+00:00')
            self.assertIsNone(doc.metadata['statut'])

    def test_evenement_manquant_refuse(self):
        with self.assertRaises(ValueError): construire_index(self.chunks.iloc[:2],self.v[:2],self.events.id)

    def test_vecteurs_invalides_refuses(self):
        for v in [self.v[:2],np.zeros_like(self.v),np.full_like(self.v,np.nan)]:
            with self.assertRaises(ValueError): construire_index(self.chunks,v,self.events.id)

    def test_documents_desordonnes_detectes(self):
        with self.assertRaises(ValueError): verifier_couverture(self.base,self.chunks.iloc[::-1],self.events.id)

    def test_corruption_fichiers_detectee(self):
        with tempfile.TemporaryDirectory() as d:
            sauvegarder_index(self.base,d)
            with (Path(d)/'index.faiss').open('ab') as f: f.write(b'x')
            with self.assertRaises(ValueError): charger_index(d)

    def test_requetes_invalides(self):
        for args in [{'question':''},{'vecteur':[0]*DIMENSION},{'vecteur':[1,2]},
                     {'question':'Jazz','k':0},{'question':'Jazz','vecteur':self.v[0]}]:
            with self.assertRaises(ValueError): rechercher(self.base,**args)


if __name__=='__main__': unittest.main()
