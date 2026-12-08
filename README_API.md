# API FastAPI — Guide du notebook 09

Ce guide explique comment utiliser l’API dans le [notebook 09](notebooks/machine_learning/09_realtime_inference.ipynb), comprendre une prédiction et vérifier les erreurs de validation.

## Ce que fait l’API

L’API reçoit une demande BNPL en JSON et utilise un modèle déjà entraîné pour estimer le risque de non-remboursement.

```text
Demande JSON → validation → modèle → probabilité et classe de risque
```

La route de prédiction est **`POST /v1/predict`**. Le modèle est chargé au démarrage ; chaque requête utilise ensuite ce modèle en mémoire.

## 1. Préparer le notebook

Depuis la racine du projet, installe les dépendances :

```bash
poetry install
poetry env info --executable
```

Sélectionne cet environnement Python comme noyau du notebook, puis exécute les cellules dans l’ordre.

Les **cellules 1 à 3** vérifient l’environnement, les imports et le modèle. Pour continuer, le modèle doit être disponible dans `artifacts/models/`, approuvé (`approved_for_inference=True`) et compatible avec `application_risk`.

## 2. Lancer l’API — cellule 4

Exécute la cellule : elle lance en arrière-plan **`poetry run bnpl-api`**, crée une clé temporaire et la conserve pour les requêtes suivantes. Tu n’as aucune clé à copier et aucun autre terminal à ouvrir.

**La clé API contrôle l’accès au service.** Le notebook l’envoie dans l’en-tête HTTP `X-API-Key`. Elle ne sert pas au calcul du score.

Attends le message **API prête**, puis utilise :

- **http://127.0.0.1:8000/health/ready** : vérifier que le service est prêt.
- **http://127.0.0.1:8000/docs** : consulter la documentation interactive.

L’adresse `/` seule renvoie **404**, car aucune page d’accueil n’est définie. Si le port 8000 est occupé, arrête l’autre serveur ou change `api_port` dans la cellule.

## 3. Envoyer les quatre demandes — cellule 5

Un `live_payload` est le dictionnaire Python contenant les données envoyées à l’API : âge, revenu, montant de l’achat, etc.

| Demande | Données | Résultat attendu |
|---|---|---|
| `live_payload_1` | Première demande valide | **200** et une prédiction |
| `live_payload_2` | Deuxième demande valide | **200** et une prédiction |
| `live_payload_3` | Revenu fourni comme texte : `"4000"` | **422** : type incorrect |
| `live_payload_4` | Champ `age` absent | **422** : champ obligatoire manquant |

**Pydantic valide la structure et les types avant la prédiction.** Ici, une chaîne numérique n’est pas convertie automatiquement en nombre. Le validateur métier vérifie ensuite les bornes et catégories autorisées.

La cellule affiche les détails Pydantic localement pour expliquer le champ en erreur. La réponse HTTP reste générique. Les deux réponses **422 sont attendues** : elles montrent que les données incorrectes sont rejetées.

## 4. Lire une prédiction

| Champ | À comprendre |
|---|---|
| `user_id` | Identifiant de la demande |
| `default_probability` | Probabilité estimée de non-remboursement ; `0.056` correspond à environ **5,6 %** |
| `default_risk_class` | **0 : Repayment predicted** ; **1 : Non-repayment predicted** |
| `decision_threshold` | Seuil utilisé pour déterminer la classe |
| `risk_band` | Niveau de risque associé à la probabilité |
| `model_version` | Version du modèle utilisé |
| `scoring_timestamp` | Date et heure UTC de la prédiction |
| `request_id` | Identifiant permettant de retrouver cet appel dans les logs |

La règle est :

```python
default_risk_class = int(default_probability >= decision_threshold)
```

Par exemple, avec une probabilité de `0.056` et un seuil de `0.294`, la classe vaut **0**. Cela indique une prédiction de remboursement, pas une garantie. Le notebook ajoute `predicted_class` pour afficher le libellé lisible ; ce champ ne vient pas de la réponse API.

## 5. Comprendre les tests complémentaires — cellules 6 à 11

Ces cellules utilisent **`TestClient`** : elles appellent une application de test en mémoire, sans passer par le serveur réseau lancé à la cellule 4.

| Cellules | Vérification | Résultat attendu |
|---|---|---|
| 6–7 | Préparer l’application et vérifier santé et modèle | Assertions réussies et contrat affiché |
| 8 | Vérifier une prédiction | Probabilité entre 0 et 1 ; classe cohérente avec le seuil |
| 9 | Envoyer des requêtes volontairement incorrectes | Statuts conformes aux erreurs attendues |
| 10 | Comparer les scores API et batch sur 25 demandes | Même probabilité, classe, bande et version |
| 11 | Mesurer 30 requêtes et vérifier les métriques | Latences p50, p95, p99 et métriques disponibles |

La cellule 10 nécessite `data/processed/test_features.csv`. Les latences de la cellule 11 mesurent les appels locaux en mémoire : elles n’incluent pas le réseau. **p95** signifie que 95 % des durées mesurées sont inférieures ou égales à cette valeur.

## 6. Lire les erreurs et les logs

| Statut | Signification | Action |
|---|---|---|
| **401** | Clé absente ou incorrecte | Utiliser la même clé que le serveur |
| **404** | Route inexistante | Vérifier le chemin demandé |
| **413** | Corps trop volumineux | Réduire la taille de la requête |
| **415** | Type de contenu incorrect | Envoyer du JSON |
| **422** | Données invalides | Vérifier les champs, types et bornes |
| **503** | Service indisponible ou saturé | Vérifier sa disponibilité puis réessayer |
| **500** | Erreur interne | Consulter les logs avec le `request_id` |

L’API utilise **Loguru**, avec des logs structurés en JSON. `model_ready` indique que le modèle est prêt ; `prediction_completed` indique qu’une prédiction a abouti. Un événement avec `request_id="startup"` correspond à la prédiction de vérification réalisée au démarrage.

## 7. Arrêter l’API — cellule 12

Exécute **Arrêter l’API** à la fin, même si un test a échoué. Cette cellule termine uniquement le serveur créé par le notebook et libère son port.

## Où lire le code de l’API

| Fichier | Rôle |
|---|---|
| [schemas.py](src/bnpl_credit_risk/api/schemas.py) | Contrats Pydantic des demandes et réponses |
| [service.py](src/bnpl_credit_risk/api/service.py) | Chargement du modèle et prédiction |
| [app.py](src/bnpl_credit_risk/api/app.py) | Routes HTTP, authentification et erreurs |
| [settings.py](src/bnpl_credit_risk/api/settings.py) | Configuration du serveur |
| [middleware.py](src/bnpl_credit_risk/api/middleware.py) | Logs des requêtes, limites et métriques |

Pour le lancement hors notebook et le déploiement, consulte le [guide d’exploitation](docs/realtime_api.md).
