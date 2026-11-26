# Puls-Events

Chatbot de sorties culturelles en Île-de-France : recherche dans OpenAgenda avec FAISS et LangChain, puis réponse Mistral avec sources. Chaque question est indépendante.

## Lancement

À la racine du projet, créer `.env` avec `MISTRAL_API_KEY=votre_cle`. Internet et des crédits Mistral sont nécessaires.

**Docker Desktop**, en mode conteneurs Linux :
```powershell
docker compose build api
docker compose run --rm api python -m scripts.indexer
docker compose up -d api
```
Ouvrir [le chatbot](http://127.0.0.1:8000/) ou [Swagger](http://127.0.0.1:8000/docs). Ensuite, `docker compose up -d api` suffit ; arrêter avec `docker compose down`. Les données restent dans `data/`. Le bouton **Actualiser depuis OpenAgenda** reconstruit la base et peut consommer des crédits.



**Depuis VS Code**, avec uv et Python 3.12 :
```powershell
uv sync --locked
```
Ouvrir `Construction RAG.ipynb` et choisir le noyau `.venv`. Si l’index existe déjà, exécuter **1. Imports** puis **17. Lancer le chatbot local**. Pour construire l’index, exécuter d’abord les sections **1 à 12**. Arrêter le serveur avec `serveur_puls.terminate()`. Le notebook et Docker utilisent le même port.

## Organisation

```text
.
├── README.md                         Guide de lancement et organisation
├── Construction RAG.ipynb            Collecte, indexation, comparaison des réponses et lancement du chatbot
├── requirements.txt                  Dépendances Python
├── pyproject.toml                    Configuration du projet et dépendances
├── uv.lock                           Versions verrouillées
├── .python-version                   Version Python
├── Dockerfile                        Construction de l’image de l’application
├── compose.yaml                      Service Docker, port et volume de données
├── .dockerignore                     Fichiers exclus de l’image Docker
├── .gitignore                        Fichiers exclus du suivi Git
├── .vscode/
│   └── settings.json                 Chargement du .env dans le terminal Python
├── scripts/                          Chatbot, indexation et évaluation
│   ├── api/                          Application FastAPI et lancement depuis le notebook
│   ├── utils/                        Collecte, préparation, vectorisation et index FAISS
│   └── tests/                        Tests unitaires et fonctionnels
├── docs/
│   └── api.md                        Routes HTTP et exemple d’appel
├── data/
│   ├── references_humaines.json      Questions et réponses attendues pour Ragas
│   ├── references_humaines.md        Sources et état de validation des références
│   ├── comparaison_modeles.json      Réponses et durées de Small et Large (section 16)
│   ├── evaluation_livraison.json     Résultats Ragas de l’essai de livraison
│   ├── evaluation_ragas.json         Résultats du dernier lancement de Ragas
│   └── evaluation_ragas_erreurs.json Échecs de génération lors du dernier lancement de Ragas
└── Livrables/
    ├── Rapport Technique RM.docx    Architecture, choix, résultats et limites
    ├── Soutenance Puls-Events Cyberpunk.pptx  Présentation de soutenance
    ├── Schéma de séquence RAG - Puls-Events détaillé.pdf  Parcours d’une question dans le RAG
    └── Fiche+d'auto-évaluation+editable+-+Concevez+et+déployez+un+système+RAG.pdf
                                     Grille des critères de réussite
```

Les notes de travail, les consignes locales, `.env`, les environnements Python, la collecte CSV, les caches de vecteurs et l’index FAISS sont ignorés par Git.

### Interface, API et chatbot

- [`scripts/MistralChat.py`](scripts/MistralChat.py) affiche le formulaire Streamlit et envoie la question à `POST /ask`. Il présente la réponse, les liens vers les fiches sources et les temps de traitement. Le bouton d’actualisation appelle `POST /rebuild` et affiche le nombre d’événements et de passages indexés.
- [`scripts/api/__init__.py`](scripts/api/__init__.py) crée l’application FastAPI et y monte l’interface Streamlit. Il valide les questions et transmet les demandes au service RAG. Il expose aussi l’état et les métadonnées de l’index et traduit les échecs en réponses HTTP.
- [`scripts/api/lancement.py`](scripts/api/lancement.py) permet à la dernière cellule du notebook d’ouvrir le chatbot. Il réutilise le serveur Puls-Events s’il est déjà disponible. Sinon, il démarre Uvicorn, attend que l’API réponde, puis ouvre le navigateur et renvoie le processus pour permettre son arrêt depuis le notebook.
- [`scripts/service_rag.py`](scripts/service_rag.py) garde l’index FAISS en mémoire pour le réutiliser à chaque question. Lors d’une actualisation, il enchaîne le téléchargement OpenAgenda, la préparation, la vectorisation et la construction de l’index. Il vérifie le nouvel index avant de remplacer celui en service.
- [`scripts/chatbot.py`](scripts/chatbot.py) convertit la question en vecteur, cherche les passages similaires dans FAISS et prépare les fiches à transmettre à Mistral avec LangChain. Il écarte les événements dont toutes les séances sont terminées et sélectionne les horaires en fonction de la date demandée. Il définit les consignes de réponse, contrôle que les sources citées proviennent du contexte et mesure la durée de chaque étape.

### Préparation des données et construction de l’index

- [`scripts/indexer.py`](scripts/indexer.py) est le point d’entrée de `python -m scripts.indexer`, utilisé notamment lors du premier lancement Docker. Il déclenche la reconstruction via le service RAG puis affiche le nombre d’événements et de passages indexés.
- [`scripts/utils/data_loader.py`](scripts/utils/data_loader.py) télécharge l’export OpenAgenda et sélectionne les événements d’Île-de-France ayant une séance dont la fin remonte à moins d’un an ou se situe dans le futur. Il retire le HTML, normalise les dates, conserve la version la plus récente de chaque fiche et repère les événements culturels à partir des titres et mots-clés. Il produit un tableau prêt pour l’indexation, avec notamment les lieux, les séances et les URL sources.
- [`scripts/utils/collecte.py`](scripts/utils/collecte.py) sauvegarde et relit l’export brut dans le CSV local utilisé par le notebook. Il préserve les identifiants sous forme de texte et conserve les séances, les mots-clés et les statuts au format JSON dans le CSV. Le notebook peut ainsi reprendre la préparation avec une collecte déjà sauvegardée.
- [`scripts/utils/vectorisation.py`](scripts/utils/vectorisation.py) découpe les descriptions en passages de 600 caractères maximum avec un chevauchement cible de 100 caractères. Il associe chaque passage à son événement et calcule un vecteur Mistral de 1 024 dimensions par passage. Il vérifie les vecteurs et réutilise le cache lorsque les passages, leur ordre, le modèle et la stratégie de découpage correspondent.
- [`scripts/utils/vector_store.py`](scripts/utils/vector_store.py) normalise les vecteurs et construit l’index FAISS en reliant chaque vecteur au texte et aux métadonnées de son passage. Il vérifie que tous les événements attendus sont indexés, sauvegarde et recharge les fichiers, puis fournit une recherche par question ou par vecteur.
- [`scripts/utils/config.py`](scripts/utils/config.py) centralise les chemins du projet et les identifiants des modèles Mistral. Le notebook, l’indexeur et l’API utilisent ces valeurs communes pour retrouver le `.env`, le cache de vecteurs et l’index.

### Évaluation des réponses

- [`scripts/evaluate_rag.py`](scripts/evaluate_rag.py) lit les questions et leurs réponses attendues depuis un fichier JSON. Il interroge le chatbot, transmet à Ragas les réponses et le contexte utilisé, puis enregistre les scores et les durées. Il écrit les échecs de génération dans un fichier distinct et affiche les moyennes sur les réponses effectivement notées.
- [`scripts/juge_ragas.py`](scripts/juge_ragas.py) relie les métriques Ragas à Mistral et calcule quatre scores par réponse. La fidélité mesure l’appui sur les fiches, la pertinence mesure l’adéquation à la question, le rappel du contexte mesure la présence des faits attendus dans les fiches récupérées et l’exactitude factuelle compare la réponse produite à la référence.

### Tests automatisés

- [`scripts/tests/api_test.py`](scripts/tests/api_test.py) appelle les routes FastAPI avec un service RAG simulé. Il vérifie le format des réponses, le rejet des questions invalides, l’accès à Swagger, l’appel à la reconstruction et les messages d’erreur renvoyés au client.
- [`scripts/tests/test_chatbot.py`](scripts/tests/test_chatbot.py) utilise un petit index et une génération simulée pour tester la sélection des séances, le contenu transmis au modèle et les sources renvoyées. Il vérifie aussi les réponses de clarification, le rejet des références inventées et les nouvelles tentatives après une réponse HTTP 429 de Mistral.
- [`scripts/tests/test_indexation.py`](scripts/tests/test_indexation.py) vérifie que FAISS classe les passages selon leur similarité et que les textes, les dates et les séances sont conservés après sauvegarde et rechargement. Il couvre aussi les vecteurs invalides, les événements manquants et les fichiers incohérents ou corrompus.
- [`scripts/tests/test_livraison.py`](scripts/tests/test_livraison.py) simule un démarrage sans index, puis vérifie qu’une reconstruction rend disponibles `/health`, `/metadata` et une réponse à `/ask` avec ses durées. Il teste aussi la conservation des scores lorsque l’une des métriques Ragas échoue.
- [`scripts/tests/test_preparation_vectorisation.py`](scripts/tests/test_preparation_vectorisation.py) vérifie la collecte et sa réutilisation depuis le CSV, le nettoyage des fiches, le découpage des descriptions et l’association entre passages et vecteurs. Il contrôle aussi que le cache est réutilisé quand les entrées correspondent et recalculé lorsqu’elles changent.
- [`scripts/tests/test_service_rag.py`](scripts/tests/test_service_rag.py) reconstruit un index sur un corpus artificiel en réutilisant un cache de vecteurs. Il vérifie qu’un échec de vectorisation lors d’une actualisation laisse l’index précédent disponible en mémoire et sur le disque.

## API

Le [guide de l’API locale](docs/api.md) décrit les routes et donne un exemple d’appel PowerShell. Pour voir toutes les fiches indexées ayant une séance en cours ou à venir, demander « Peux-tu me donner tous les événements ? ».

## Tests et évaluation

Pour comparer les modèles de génération, exécuter **1. Imports** puis **16. Comparer Mistral Small et Mistral Large** dans le notebook avec un index déjà construit. La section 16 affiche les durées puis les réponses côte à côte. Elle utilise l’API Mistral et remplace [`data/comparaison_modeles.json`](data/comparaison_modeles.json) par le nouvel essai.

Tests techniques avec services externes simulés :

```powershell
uv run --locked python -m unittest discover -s scripts/tests -p '*test*.py' -v
```

Évaluation réelle avec Mistral et Ragas, après validation humaine des références et vérification de leurs dates dans le corpus :

```powershell
uv run --locked python -m scripts.evaluate_rag data/references_humaines.json
```
