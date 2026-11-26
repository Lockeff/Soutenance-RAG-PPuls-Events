"""Évaluer des réponses contre des références humaines JSON ; appels Mistral payants."""
import argparse
import asyncio
import statistics
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from scripts.utils.config import FICHIER_ENV
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from scripts.chatbot import ChatbotEvenements, ReponseRejetee, contexte_modele


class Reference(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1, description='Réponse attendue rédigée et validée par un humain.')


def charger_references(chemin):
    lignes = TypeAdapter(list[Reference]).validate_json(Path(chemin).read_text(encoding='utf-8'))
    if not lignes:
        raise ValueError('Le jeu de références est vide.')
    return lignes


def preparer_evaluation(references, bot, fichier_erreurs):
    lignes, erreurs = [], []
    fichier_erreurs = Path(fichier_erreurs)
    fichier_erreurs.parent.mkdir(parents=True, exist_ok=True)
    fichier_erreurs.write_text('[]\n', encoding='utf-8')
    for numero, reference in enumerate(references, 1):
        print(f'Question {numero}/{len(references)} : {reference.question}', flush=True)
        try:
            resultat = bot.repondre(reference.question)
            print('  Temps (ms) :', resultat['temps_ms'], flush=True)
            ligne = dict(temps_ms=resultat['temps_ms'], user_input=reference.question, response=resultat['reponse'],
                reference=reference.reference, retrieved_contexts=[
                    json.dumps(fiche, ensure_ascii=False, separators=(',', ':'))
                    for fiche in contexte_modele(resultat['contexte'])])
        except Exception as erreur:
            echec = dict(question=reference.question, reference=reference.reference,
                         type_erreur=type(erreur).__name__)
            if isinstance(erreur, ReponseRejetee):
                echec.update(motif=str(erreur), sortie_rejetee=erreur.sortie)
            else:
                echec['motif'] = 'Échec technique pendant la génération ; vérifier le service et sa configuration.'
            erreurs.append(echec)
            fichier_erreurs.write_text(json.dumps(erreurs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print(f'  Échec : {type(erreur).__name__}. Question exclue des scores.')
            continue
        lignes.append(ligne)
    print(f'{len(lignes)}/{len(references)} réponses retenues ; {len(erreurs)} échecs. '
          'Les moyennes porteront uniquement sur les réponses retenues.')
    return lignes


def evaluer(references, sortie):
    load_dotenv(FICHIER_ENV, override=True)
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    # Remplacer les scores précédents pour ne pas les confondre avec ce nouvel essai.
    sortie.write_text('[]\n', encoding='utf-8')
    lignes = preparer_evaluation(references, ChatbotEvenements(),
                                sortie.with_name(sortie.stem + '_erreurs.json'))
    if not lignes:
        raise SystemExit('Évaluation interrompue : aucune réponse obtenue. Consulter le fichier des erreurs.')
    # Imports tardifs : --help et la validation des références restent sans appels API.
    os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
    from scripts.juge_ragas import mesurer
    scores = asyncio.run(mesurer(lignes))
    sortie.write_text(json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for nom in scores[0]['scores']:
        valeurs = [r['scores'][nom] for r in scores if r['scores'][nom] is not None]
        moyenne = f'{statistics.mean(valeurs):.3f}' if valeurs else 'indéfinie'
        print(f'{nom} : {moyenne} ({len(valeurs)}/{len(references)} questions notées)')
    if len(scores) != len(references) or any(r['erreurs_metriques'] for r in scores):
        raise SystemExit('Évaluation partielle : consulter les résultats et le fichier des erreurs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references', help='JSON : liste de {question, reference}, annotée par un humain.')
    parser.add_argument('--sortie', default='data/evaluation_ragas.json')
    args = parser.parse_args()
    evaluer(charger_references(args.references), args.sortie)


if __name__ == '__main__':
    main()
