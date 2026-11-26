"""Tests HTTP fonctionnels en mémoire, sans appel Mistral."""
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from scripts.api import creer_api


class APITests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.service.repondre.return_value = dict(statut='precision', reponse='Quelle ville ?',
            sources=[], modele='simulation', contexte=[{'interne': True}])
        self.service.reconstruire.return_value = dict(evenements=2, chunks=3)
        self.client = self.enterContext(TestClient(creer_api(self.service)))

    def test_question_et_reutilisation(self):
        for _ in range(2):
            r = self.client.post('/ask', json={'question': ' Jazz ? '})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['reponse'], 'Quelle ville ?')
            self.assertNotIn('contexte', r.json())
        self.service.charger.assert_called_once()
        self.service.repondre.assert_called_with('Jazz ?')

    def test_mauvaises_requetes(self):
        for corps in [{}, {'question': ''}, {'question': '  '}, {'question': 3},
                      {'question': 'x' * 4001}, {'question': 'Jazz', 'cle': 'secret'}]:
            self.assertEqual(self.client.post('/ask', json=corps).status_code, 422)
        self.assertEqual(self.client.post('/ask', content='{').status_code, 422)
        self.service.repondre.assert_not_called()

    def test_rebuild_et_swagger(self):
        self.assertEqual(self.client.post('/rebuild').json(), {'evenements': 2, 'chunks': 3})
        self.assertEqual(self.client.get('/rebuild').status_code, 405)
        self.assertEqual(self.client.get('/docs').status_code, 200)
        self.assertIn('/ask', self.client.get('/openapi.json').json()['paths'])

    def test_erreurs_sans_secret(self):
        for erreur, code in [(RuntimeError('429 secret'), 429), (ValueError('secret'), 503)]:
            self.service.repondre.side_effect = erreur
            r = self.client.post('/ask', json={'question': 'Jazz ?'})
            self.assertEqual(r.status_code, code)
            self.assertNotIn('secret', r.text)
        self.service.reconstruire.side_effect = ValueError('secret')
        self.assertEqual(self.client.post('/rebuild').status_code, 503)


if __name__ == '__main__':
    unittest.main()
