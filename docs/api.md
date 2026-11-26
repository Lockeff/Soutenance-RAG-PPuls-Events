# API locale Puls-Events

Démarrer le service en suivant le [README](../README.md#lancement). La [documentation Swagger](http://127.0.0.1:8000/docs) permet d’essayer les routes dans le navigateur.

| Route | Entrée | Résultat |
| --- | --- | --- |
| `POST /ask` | Objet JSON avec `question` (1 à 4 000 caractères) | `reponse`, `statut`, `sources`, `modele` et `temps_ms` |
| `POST /rebuild` | Sans corps | Télécharge OpenAgenda, reconstruit l’index et renvoie `evenements` et `chunks` |
| `GET /health` | Sans paramètre | HTTP 200 si l’index est chargé, HTTP 503 sinon |
| `GET /metadata` | Sans paramètre | Source, région, nombre de passages, dimension des vecteurs et modèles utilisés |

Pour une demande explicite de catalogue complet, comme « Peux-tu me donner tous les événements ? », `/ask` renvoie le statut `catalogue` et place dans `sources` tous les événements indexés ayant une séance en cours ou à venir. Ce parcours fonctionne sans appel à Mistral.

## Poser une question depuis PowerShell

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json; charset=utf-8' -Body '{"question":"Où écouter du jazz à Paris ?"}'
```
