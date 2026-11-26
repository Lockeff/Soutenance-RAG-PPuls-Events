"""Contrôles des données et de la persistance, sans réseau ni clé Mistral."""

import json
import tempfile
import unittest
from contextlib import chdir
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_mistralai import MistralAIEmbeddings
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from scripts.utils.data_loader import convertir_seances
from scripts.utils.collecte import charger_collecte, sauvegarder_collecte
from scripts.utils.vectorisation import (
    DIMENSION, TAILLE_CHUNK, preparer_chunks, vectoriser_chunks,
)

RACINE = Path(__file__).resolve().parents[2]
CELLULES = {
    cellule["id"]: "".join(cellule["source"])
    for cellule in json.loads(
        (RACINE / "Construction RAG.ipynb").read_text(encoding="utf-8")
    )["cells"] if cellule["cell_type"] == "code"
}


class FauxEmbeddings(Embeddings):
    """Double de test : ces nombres ne représentent aucune sémantique."""

    def __init__(self):
        self.appels = []

    def embed_documents(self, texts):
        self.appels.append(texts)
        return [[float(len(texte))] * DIMENSION for texte in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class PreparationTests(unittest.TestCase):
    def preparer(self):
        ligne = dict(
            uid="001", title_fr="<p>THÉÂTRE</p>", description_fr="Un spectacle.",
            longdescription_fr="<p>Une pièce &amp; un concert.</p><style>invisible</style>",
            location_name="Salle", location_address="Rue", location_city="Paris",
            location_region="Île-de-France", conditions_fr=None, canonicalurl="https://example.org",
            updatedat="2026-10-29T09:00:00+01:00", lastdate_end="2026-11-01T22:00:00+01:00",
            timings=json.dumps([dict(begin="2026-11-01T20:00:00+01:00",
                                     end="2026-11-01T22:00:00+01:00")]),
            status='{"id": 1}', category=None, keywords_fr=["<b>Théâtre</b>"],
        )
        lignes = [ligne,
                  dict(ligne, updatedat="2025-12-01T00:00:00.193000Z", longdescription_fr="Version ancienne"),
                  dict(ligne, uid="002", title_fr="Forum recrutement", keywords_fr=[]),
                  dict(ligne, uid="003", title_fr="Une soirée", keywords_fr=["Jazz"]),
                  dict(ligne, uid="004", description_fr="", longdescription_fr="")]
        contexte = {"df_brut": pd.DataFrame(lignes), "display": lambda *a: None}
        for identifiant in ("cell-03", "nettoyage", "doublons", "filtre-culturel", "tableau-final"):
            exec(CELLULES[identifiant], contexte)
        return contexte

    def test_types_nettoyage_doublons_et_filtre(self):
        contexte = self.preparer()
        resultat = contexte["df_evenements"]
        self.assertEqual(resultat.id.tolist(), ["001", "003"])
        self.assertEqual(resultat.description.tolist(), ["Une pièce & un concert."] * 2)
        self.assertEqual(str(resultat.statut.dtype), "Int64")
        self.assertEqual(str(resultat.est_culturel.dtype), "bool")
        self.assertEqual(resultat.mots_cles.iloc[0], ["Théâtre"])
        self.assertIsInstance(resultat.seances.iloc[0][0]["begin"], pd.Timestamp)
        self.assertEqual(contexte["df_brut"].title_fr.iloc[0], "<p>THÉÂTRE</p>")

    def test_filtre_accents_et_mots_entiers(self):
        filtre = self.preparer()["est_culturel"]
        self.assertTrue(filtre("THÉÂTRE", []))
        self.assertTrue(filtre("Une soirée", ["Jazz vocal"]))
        self.assertTrue(filtre("Visite-guidée", []))
        self.assertFalse(filtre("Artisan et formation", []))
        self.assertFalse(filtre("Forum recrutement", []))

    def test_date_invalide_signalee(self):
        with self.assertRaises(ValueError):
            convertir_seances('[{"begin": "invalide", "end": "2026-11-01"}]')


class CollecteTests(unittest.TestCase):
    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()
        self.addCleanup(self.dossier.cleanup)
        self.chemin = Path(self.dossier.name) / "data" / "collecte.csv"
        self.df = PreparationTests().preparer()["df_brut"]
        self.df["lastdate_end"] = "2099-11-01T22:00:00+01:00"

    def extraire(self, *, reponse=None, **variables):
        contexte = {"display": lambda *a: None, **variables}
        exec(CELLULES["cell-03"], contexte)
        appel = Mock(return_value=reponse) if reponse is not None else Mock(
            side_effect=AssertionError("Appel réseau interdit")
        )
        with patch("scripts.utils.data_loader.urlopen", appel), patch("scripts.utils.collecte.FICHIER_COLLECTE", self.chemin):
            exec(CELLULES["extraction"], contexte)
        return contexte, appel

    def test_csv_preserve_textes_identifiants_json_et_nettoyage(self):
        self.df.loc[0, "description_fr"] = 'NA, "été"\nThéâtre 🎭'
        self.df.loc[0, "location_name"] = "NULL"
        original = self.df.copy(deep=True)
        sauvegarder_collecte(self.df, self.chemin)
        resultat = charger_collecte(self.chemin)
        self.assertEqual(resultat.uid.tolist(), self.df.uid.tolist())
        self.assertEqual(resultat.description_fr.iloc[0], 'NA, "été"\nThéâtre 🎭')
        self.assertEqual(resultat.location_name.iloc[0], "NULL")
        self.assertEqual(resultat.keywords_fr.tolist(), self.df.keywords_fr.tolist())
        self.assertEqual(resultat.timings.iloc[0], json.loads(self.df.timings.iloc[0]))
        self.assertEqual(resultat.status.iloc[0], {"id": 1})
        pd.testing.assert_frame_equal(self.df, original)
        prepares = []
        for donnees in (original, resultat):
            contexte = {"df_brut": donnees, "display": lambda *a: None}
            for identifiant in ("cell-03", "nettoyage", "doublons", "filtre-culturel", "tableau-final"):
                exec(CELLULES[identifiant], contexte)
            prepares.append(contexte["df_evenements"])
        pd.testing.assert_frame_equal(*prepares)

    def test_csv_prioritaire_sans_reseau_et_filtre_dates_local(self):
        self.df.loc[1, "lastdate_end"] = "2000-01-01T00:00:00Z"
        sauvegarder_collecte(self.df, self.chemin)
        contexte, appel = self.extraire(df_brut=pd.DataFrame())
        appel.assert_not_called()
        self.assertEqual(len(contexte["df_brut"]), len(self.df) - 1)
        self.assertEqual(contexte["df_brut"].uid.iloc[0], "001")

    def test_csv_absent_telecharge_meme_si_tableau_deja_en_memoire(self):
        donnees = self.df.copy()
        donnees.loc[0, "title_fr"] = "Concert téléchargé"
        reponse = BytesIO(json.dumps(donnees.to_dict(orient="records")).encode("utf-8"))
        reponse.headers = {}
        contexte, appel = self.extraire(reponse=reponse, df_brut=self.df)
        appel.assert_called_once()
        self.assertTrue(self.chemin.exists())
        self.assertEqual(charger_collecte(self.chemin).title_fr.iloc[0], "Concert téléchargé")
        self.assertEqual(contexte["df_brut"].title_fr.iloc[0], "Concert téléchargé")

    def test_execution_notebook_initiale_puis_relance_sans_reseau(self):
        reponse = BytesIO(json.dumps(self.df.to_dict(orient="records")).encode("utf-8"))
        reponse.headers = {}
        premier, appel = self.extraire(reponse=reponse)
        appel.assert_called_once()
        second, appel = self.extraire()
        appel.assert_not_called()
        modele = FauxEmbeddings()
        # Simuler une ancienne fonction déjà importée : la cellule doit relire le fichier.
        with chdir(self.dossier.name), patch(
            "scripts.utils.vectorisation.vectoriser_chunks",
            side_effect=AssertionError("Ancienne version encore en mémoire"),
        ), patch("langchain_mistralai.MistralAIEmbeddings", return_value=modele), patch.dict(
            "os.environ", {"MISTRAL_API_KEY": "test-factice"},
        ), patch("dotenv.load_dotenv"):
            for contexte in (premier, second):
                for identifiant in ("nettoyage", "doublons", "filtre-culturel", "tableau-final",
                                    "chunks", "vectorisation", "tests", "indexation", "tests-index"):
                    exec(CELLULES[identifiant], contexte)
        pd.testing.assert_frame_equal(premier["df_evenements"], second["df_evenements"])
        np.testing.assert_array_equal(premier["vecteurs_chunks"], second["vecteurs_chunks"])
        self.assertEqual(len(modele.appels), 1)

    def test_echec_ecriture_conserve_csv_existant(self):
        sauvegarder_collecte(self.df, self.chemin)
        contenu = self.chemin.read_bytes()
        with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("Disque indisponible")):
            with self.assertRaises(OSError):
                sauvegarder_collecte(self.df, self.chemin)
        self.assertEqual(self.chemin.read_bytes(), contenu)
        self.assertFalse(self.chemin.with_suffix(".csv.tmp").exists())


class VectorisationTests(unittest.TestCase):
    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()
        self.addCleanup(self.dossier.cleanup)
        self.chemin = Path(self.dossier.name) / "vecteurs.npz"
        self.df = pd.DataFrame({"id": ["001", "002", "003"],
                                "description": ["Concert", "Exposition", "Danse"]})
        self.modele = FauxEmbeddings()

    def calculer(self, **options):
        return vectoriser_chunks(preparer_chunks(self.df), self.chemin, **options)

    def test_lots_et_association_identifiants(self):
        vecteurs = self.calculer(embeddings=self.modele, taille_lot=2)
        self.assertEqual(self.modele.appels, [["Concert", "Exposition"], ["Danse"]])
        np.testing.assert_array_equal(vecteurs[:, 0], [7, 10, 5])
        self.assertEqual(vecteurs.dtype, np.float32)
        with np.load(self.chemin, allow_pickle=False) as sauvegarde:
            self.assertEqual(sauvegarde["ids_chunks"].tolist(), ["001:0", "002:0", "003:0"])
            self.assertEqual(json.loads(sauvegarde["textes"].item()),
                             self.df.description.tolist())

    def test_decoupage_couverture_unicode_metadonnees_et_chevauchement(self):
        for texte in ("é🎭漢" * 4000, "a" * 20000, "Concert à Paris. " * 1500):
            with self.subTest(debut=texte[:20]):
                evenements = pd.DataFrame({"id": ["001"], "description": [texte],
                    "ville": ["Paris"], "seances": [[{"begin": "2099-01-01"}]]})
                morceaux = preparer_chunks(evenements)
                self.assertGreater(len(morceaux), 1)
                self.assertTrue(morceaux.id_chunk.is_unique)
                self.assertTrue(morceaux.texte_chunk.str.len().between(1, TAILLE_CHUNK).all())
                fin = 0
                for m in morceaux.itertuples():
                    self.assertLessEqual(m.debut_caractere, fin)
                    self.assertEqual(texte[m.debut_caractere:m.fin_caractere], m.texte_chunk)
                    self.assertEqual(m.id_evenement, "001")
                    self.assertEqual(m.ville, "Paris")
                    self.assertEqual(m.seances, [{"begin": "2099-01-01"}])
                    fin = max(fin, m.fin_caractere)
                self.assertEqual(fin, len(texte))
                self.assertLess(morceaux.debut_caractere.iloc[1], morceaux.fin_caractere.iloc[0])

    def test_un_vecteur_par_chunk_sans_moyenne_ni_permutation(self):
        self.df.loc[1, "description"] = "A" * 1000 + "B" * 1000
        chunks = preparer_chunks(self.df)
        def repondre(textes):
            resultat = np.zeros((len(textes), DIMENSION), dtype=np.float32)
            for i, texte in enumerate(textes):
                resultat[i, 0] = texte.count("A") + 1
                resultat[i, 1] = texte.count("B") + 1
            return resultat.tolist()
        with patch.object(self.modele, "embed_documents", side_effect=repondre) as appel:
            vecteurs = self.calculer(embeddings=self.modele, taille_lot=2)
        recus = [t for c in appel.call_args_list for t in c.args[0]]
        self.assertEqual(recus, chunks.texte_chunk.tolist())
        self.assertGreater(len(vecteurs), len(self.df))
        np.testing.assert_array_equal(vecteurs, np.array(repondre(recus), dtype=np.float32))
        self.assertEqual(chunks.id_evenement.tolist(), ["001", "002", "002", "002", "002", "003"])
        with np.load(self.chemin, allow_pickle=False) as sauvegarde:
            self.assertEqual(sauvegarde["ids_evenements"].tolist(), chunks.id_evenement.tolist())
            self.assertEqual(json.loads(sauvegarde["textes"].item()), recus)
        np.testing.assert_array_equal(self.calculer(), vecteurs)

    def test_description_courte_reste_entiere(self):
        chunks = preparer_chunks(self.df)
        self.assertEqual(chunks.texte_chunk.tolist(), self.df.description.tolist())
        self.assertEqual(chunks.numero_chunk.tolist(), [0, 0, 0])

    def test_identifiant_evenement_change_invalide_cache(self):
        self.calculer(embeddings=self.modele)
        chunks = preparer_chunks(self.df)
        chunks.loc[0, "id_evenement"] = "autre"
        vectoriser_chunks(chunks, self.chemin, embeddings=self.modele)
        self.assertEqual(len(self.modele.appels), 2)
        with np.load(self.chemin, allow_pickle=False) as archive:
            self.assertEqual(archive["ids_evenements"][0], "autre")

    def test_ancienne_sauvegarde_reconstruite_automatiquement(self):
        np.savez_compressed(self.chemin, vecteurs=np.ones((3, DIMENSION), dtype=np.float32),
                            ids=self.df.id.to_numpy(dtype=str), modele="mistral-embed",
                            descriptions=json.dumps(self.df.description.tolist()))
        self.calculer(embeddings=self.modele)
        self.assertEqual(len(self.modele.appels), 1)
        self.calculer(embeddings=self.modele)
        self.assertEqual(len(self.modele.appels), 1)

    def test_rechargement_sans_cle_ni_appel_api(self):
        attendu = self.calculer(embeddings=self.modele)
        with patch.dict("os.environ", {}, clear=True), patch(
            "langchain_mistralai.MistralAIEmbeddings", side_effect=AssertionError("Appel interdit")
        ):
            np.testing.assert_array_equal(self.calculer(), attendu)

    def test_donnees_modifiees_reconstruction_automatique(self):
        self.calculer(embeddings=self.modele)
        self.df.loc[0, "description"] = "Nouveau concert"
        resultat = self.calculer(embeddings=self.modele)
        self.assertEqual(len(self.modele.appels), 2)
        self.assertEqual(resultat[0, 0], len("Nouveau concert"))
        np.testing.assert_array_equal(self.calculer(), resultat)

    def test_ordre_modifie_detecte(self):
        self.calculer(embeddings=self.modele)
        self.df = self.df.iloc[::-1]
        resultat = self.calculer(embeddings=self.modele)
        self.assertEqual(len(self.modele.appels), 2)
        np.testing.assert_array_equal(resultat[:, 0], [5, 10, 7])

    def test_modele_et_strategie_modifies_declenchent_recalcul(self):
        for champ in ("modele", "strategie"):
            with self.subTest(champ=champ):
                self.calculer(embeddings=self.modele)
                with np.load(self.chemin, allow_pickle=False) as archive:
                    donnees = {nom: archive[nom] for nom in archive.files}
                donnees[champ] = "ancienne-valeur"
                np.savez_compressed(self.chemin, **donnees)
                nombre_avant = len(self.modele.appels)
                self.calculer(embeddings=self.modele)
                self.assertEqual(len(self.modele.appels), nombre_avant + 1)
                self.calculer(embeddings=self.modele)
                self.assertEqual(len(self.modele.appels), nombre_avant + 1)

    def test_entrees_invalides_avant_appel(self):
        self.df["description"] = self.df["description"].astype(object)
        for valeur in ["", None, 42]:
            with self.subTest(valeur=valeur):
                self.df.loc[0, "description"] = valeur
                with self.assertRaises(ValueError):
                    self.calculer(embeddings=self.modele)
        self.assertEqual(self.modele.appels, [])

    def test_cle_absente_message_explicite(self):
        with patch.dict("os.environ", {}, clear=True), patch("scripts.utils.vectorisation.load_dotenv"):
            with self.assertRaisesRegex(ValueError, "MISTRAL_API_KEY"):
                self.calculer()
        self.assertFalse(self.chemin.exists())

    def test_vecteurs_invalides_non_enregistres(self):
        for valeur in ([[1.0]], [[0.0] * DIMENSION] * 3, [[float("nan")] * DIMENSION] * 3):
            with self.subTest():
                with patch.object(self.modele, "embed_documents", return_value=valeur):
                    with self.assertRaises(ValueError):
                        self.calculer(embeddings=self.modele)
                self.assertFalse(self.chemin.exists())

    def test_echec_reconstruction_conserve_sauvegarde(self):
        self.calculer(embeddings=self.modele)
        contenu = self.chemin.read_bytes()
        self.df.loc[0, "description"] = "Concert modifié"
        with patch.object(self.modele, "embed_documents", side_effect=RuntimeError("Panne API")):
            with self.assertRaises(RuntimeError):
                self.calculer(embeddings=self.modele)
        self.assertEqual(self.chemin.read_bytes(), contenu)

    def test_refus_http_expose_detail_et_lot_sans_modifier_sauvegarde(self):
        self.calculer(embeddings=self.modele)
        contenu = self.chemin.read_bytes()
        self.df.loc[0, "description"] = "Concert modifié"
        requete = httpx.Request("POST", "https://api.mistral.ai/v1/embeddings")
        reponse = httpx.Response(400, request=requete, json={
            "message": "Input exceeds maximum token length", "code": 3210,
        })
        erreur = httpx.HTTPStatusError("Bad Request", request=requete, response=reponse)
        with patch.object(self.modele, "embed_documents", side_effect=[
            [[1.0] * DIMENSION] * 2, erreur,
        ]):
            with self.assertRaises(httpx.HTTPStatusError) as contexte:
                self.calculer(embeddings=self.modele, taille_lot=2)
        message = str(contexte.exception)
        self.assertIn("HTTP 400", message)
        self.assertIn("['003:0']", message)
        self.assertIn("positions des chunks 2 à 2", message)
        self.assertIn("[5]", message)
        self.assertIn("Input exceeds maximum token length", message)
        self.assertIn("3210", message)
        self.assertIs(contexte.exception.response, reponse)
        self.assertIs(contexte.exception.request, requete)
        self.assertEqual(self.chemin.read_bytes(), contenu)

    def test_integration_langchain_avec_reponse_http_simulee(self):
        self.df.loc[1, "description"] = "é" * 9120
        recus = []

        def repondre(requete):
            contenu = json.loads(requete.content)
            self.assertEqual(contenu["model"], "mistral-embed")
            recus.extend(contenu["input"])
            # Simuler un serveur dont chaque caractère compte pour un token.
            if any(len(texte) > 8192 for texte in contenu["input"]):
                return httpx.Response(400, json={"message": "exceeding max 8192 tokens"})
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [float(len(texte))] * DIMENSION}
                for i, texte in enumerate(contenu["input"])
            ]})

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        with httpx.Client(base_url="https://api.mistral.ai/v1/",
                          transport=httpx.MockTransport(repondre)) as client:
            modele = MistralAIEmbeddings(api_key="test-factice", tokenizer=tokenizer, client=client)
            try:
                resultat = self.calculer(embeddings=modele)
            finally:
                import asyncio
                asyncio.run(modele.async_client.aclose())
        self.assertEqual(recus, preparer_chunks(self.df).texte_chunk.tolist())
        self.assertTrue(all(len(texte) <= TAILLE_CHUNK
                            for texte in recus))
        np.testing.assert_allclose(resultat[:, 0], [len(t) for t in recus])


if __name__ == "__main__":
    unittest.main()
