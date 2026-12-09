# Architecture de la base de données

> Base opérationnelle de la plateforme : PostgreSQL 17, schéma `bnpl`.
> Source de vérité : [models.py](../../src/bnpl_credit_risk/data_platform/models.py)
> et la migration initiale dans [migrations/versions/](../../migrations/versions/).
> Décisions associées : [decisions.md](decisions.md).

![Schéma de la base bnpl](images/schema_base_de_donnees.png)

L'image est **générée à partir du code** (`make db-diagram`) : si une table ou
une colonne change dans `models.py`, on régénère l'image et elle reste exacte.

## 1. Quel type d'architecture ?

**Ce n'est pas un schéma en étoile.** C'est un **modèle relationnel normalisé**,
de type **OLTP** (base transactionnelle).

| | Modèle normalisé (choisi) | Schéma en étoile |
|---|---|---|
| Fait pour | une application qui **écrit** : prédictions, campagnes, journal | l'**analyse** : agrégats, tableaux de bord |
| Organisation | une table par entité, reliées par des clés étrangères | une table de faits au centre, entourée de dimensions |
| Doublons | aucun : un pays, un client, une catégorie n'existent qu'une fois | acceptés dans les dimensions pour simplifier les requêtes |
| Intégrité | garantie par la base (clés étrangères, contraintes `CHECK`) | assurée surtout par le chargement |
| Données personnelles | isolées dans une seule table (`customer`), faciles à masquer | souvent recopiées dans une dimension client |

**Pourquoi ce choix** : la plateforme ne fait pas que lire. Elle écrit des
prédictions, des explications, des campagnes à valider et un journal d'audit.
Il lui faut donc des règles imposées par la base elle-même : une PD entre 0 et 1,
aucune campagne approuvée sans humain, aucun doublon d'email.

**Le cœur ressemble quand même à une étoile.** `application` est au centre, comme
une table de faits : une ligne = une demande BNPL, avec un montant et des
mensualités. Elle pointe vers des tables qui jouent le rôle de dimensions :
`customer`, `merchant`, `product_category`. `country` est rattaché à `customer` et
à `merchant` plutôt qu'à `application` : c'est donc plutôt un **flocon**, une
étoile dont les dimensions sont elles-mêmes reliées.

**Pour l'analyse**, des **vues** présentent les données à plat, façon étoile
(ex. `v_portfolio` : une ligne par demande, avec pays, catégorie, marchand et PD
déjà joints ; voir section 6). On garde ainsi l'intégrité de la base et la
simplicité des requêtes pour l'agent SQL, sans dupliquer les données.

## 2. Les 18 tables

Elles sont regroupées en 8 domaines, avec les mêmes couleurs que l'image.

| Domaine | Table | Une ligne = | Clé primaire | Lignes prévues après S3-S4 |
|---|---|---|---|---|
| Référentiels | `country` | un pays | `code` (ISO, ex. `DE`) | 6 |
| | `product_category` | une catégorie de produit | `code` (ex. `Electronics`) | 5 |
| | `employment_type` | un type d'emploi | `code` (ex. `Salaried`) | 4 |
| | `merchant` | un marchand fictif | `merchant_id` | 31 (30 + 1 ligne canari) |
| Client | `customer` | un client (identité synthétique : email, nom, téléphone…) | `customer_id` (= `user_id`) | 10 345 |
| | `customer_profile` | le profil d'un client au moment de sa demande | `customer_id` (= `user_id`) | 10 345 |
| Demande | `application` | une demande BNPL (achat en plusieurs fois) | `application_id` (= `user_id`) | 10 345 |
| | `installment_schedule` | une échéance d'un prêt | `application_id` + `installment_number` | 77 355 |
| Après l'octroi | `loan_outcome` | ce qui est arrivé au prêt (défaut, retards) | `application_id` (= `user_id`) | 10 345 |
| Sorties du modèle | `prediction` | un score calculé par une version du modèle | `prediction_id` | 0 au départ, remplie au sprint 6 |
| | `explanation` | un motif d'une prédiction, pour une méthode | `prediction_id` + `method` + `rank` | 0 au départ, remplie au sprint 7 |
| Campagnes | `campaign` | une campagne de relance ou de réactivation | `campaign_id` | 0 au départ |
| | `campaign_target` | un prêt ciblé par une campagne, relancé ou témoin | `campaign_id` + `application_id` | 0 au départ |
| | `contact_history` | un contact avec un client | `contact_id` | 0 au départ |
| Découpage et versions | `data_split` | un découpage train / test du dataset (`split_manifest.json`) | `split_id` (empreinte) | 1 par découpage enregistré |
| | `data_split_assignment` | le côté (`train` ou `test`) d'une demande dans un découpage | `split_id` + `application_id` | 10 345 par découpage |
| | `model_version` | un modèle approuvé et le découpage sur lequel il a été entraîné | `model_version` | 1 par modèle publié |
| Journal | `audit_log` | une action d'un utilisateur ou d'un agent | `event_id` | 0 au départ |

77 355 échéances = la somme des mensualités des 10 345 prêts (3, 6, 9 ou 12 chacun).

**Lien avec le dataset fourni** : la base contient les 10 345 lignes de
`data/raw/BNPL_CreditRisk_Dataset.csv`, et `user_id` est la clé partout
(`customer.source_user_id`, `customer_id` et `application_id` valent `user_id`).
Les informations inventées ne dépendent que du `user_id`, pas du découpage
train/test, qui est refait à chaque réentraînement. Pour retrouver une ligne du
dataset dans la base : `WHERE application_id = <user_id>`.

## 3. Les 20 liens entre tables

Une flèche va de la table qui porte la clé étrangère vers la table référencée.
« Plusieurs → un » : plusieurs lignes à gauche peuvent pointer vers la même ligne
à droite.

| De | Vers | Clé | Cardinalité | Sens métier |
|---|---|---|---|---|
| `customer` | `country` | `country_code` | plusieurs → un | le pays du client |
| `customer_profile` | `customer` | `customer_id` | **un → un** | le profil complète le client |
| `customer_profile` | `employment_type` | `employment_type` | plusieurs → un | son type d'emploi |
| `merchant` | `country` | `country_code` | plusieurs → un | le pays du marchand |
| `merchant` | `product_category` | `category_code` | plusieurs → un | ce que vend le marchand |
| `application` | `customer` | `customer_id` | plusieurs → un | qui demande |
| `application` | `merchant` | `merchant_id` | plusieurs → un | chez quel marchand |
| `application` | `product_category` | `product_category` | plusieurs → un | quel type d'achat |
| `installment_schedule` | `application` | `application_id` | plusieurs → un | les échéances du prêt |
| `loan_outcome` | `application` | `application_id` | **un → un** | le résultat du prêt |
| `prediction` | `application` | `application_id` | plusieurs → un | un prêt peut être scoré par plusieurs versions du modèle |
| `explanation` | `prediction` | `prediction_id` | plusieurs → un | les motifs d'un score |
| `campaign_target` | `campaign` | `campaign_id` | plusieurs → un | les cibles d'une campagne |
| `campaign_target` | `application` | `application_id` | plusieurs → un | un prêt peut être ciblé par plusieurs campagnes |
| `contact_history` | `customer` | `customer_id` | plusieurs → un | qui a été contacté |
| `contact_history` | `campaign` | `campaign_id` (optionnel) | plusieurs → un | dans le cadre de quelle campagne |
| `data_split_assignment` | `data_split` | `split_id` | plusieurs → un | les demandes d'un découpage |
| `data_split_assignment` | `application` | `application_id` | plusieurs → un | une demande peut être en train dans un découpage, en test dans un autre |
| `model_version` | `data_split` | `split_id` | plusieurs → un | sur quel découpage le modèle a été entraîné |
| `prediction` | `model_version` | `model_version` | plusieurs → un | quel modèle a produit le score |

`audit_log` n'a volontairement aucun lien : le journal doit pouvoir tout
enregistrer, même une question sur un client qui n'existe pas.

## 4. Les règles inscrites dans la structure

| Règle | Comment la base l'impose |
|---|---|
| **Le scoring ne voit pas le futur** | Tout ce qui est connu après l'octroi (`default_flag`, retards, `risk_score`, `customer_segment`) est dans `loan_outcome`, séparé de `application`. Le scoring ne lit que `customer_profile` et `application`. |
| **Données personnelles isolées** | Email, nom, téléphone et ville ne sont que dans `customer`. Le modèle n'en a pas besoin ; l'agent ne les voit que par la vue masquée `v_customer_masked`. |
| **Aucune campagne approuvée sans humain** | Contrainte `ck_campaign_approved_by_human` : statut `approved` ou `done` impossible sans `approved_by`. |
| **Une PD est une probabilité** | Contrainte `ck_prediction_pd_probability` : `pd` entre 0 et 1. |
| **Valeurs fermées** | Contraintes sur `decision` (`approve` / `reject` / `review`), `channel` (`email` / `sms` / `app`), `arm` (`treated` / `control`), `campaign_type`, `status`. |
| **Montants cohérents** | `purchase_amount > 0`, `bnpl_installments > 0`. |
| **Pas de doublon** | Email unique, nom de marchand unique, `source_user_id` unique (un client par `user_id` du CSV). |
| **Traçabilité du modèle** | Chaque `prediction` porte `model_version` (clé étrangère vers `model_version`) et `threshold`. |
| **Le modèle ne score que ce qu'il n'a jamais vu** | Déclencheur `prediction_unseen_only` : une prédiction est refusée si la demande était du côté `train` du découpage de ce modèle. Les demandes du côté `test`, ou arrivées après le découpage, sont acceptées. Voir section 5. |

Toutes les contraintes ont un nom explicite (`pk_…`, `fk_…`, `ck_…`, `uq_…`,
`ix_…`), pour des migrations stables et des messages d'erreur lisibles.

## 5. Train, test et plateforme : ce que le modèle a vu

Le modèle apprend sur les clients du côté **train** et la plateforme ne
travaille que sur ceux qu'il **n'a jamais vus** (côté test, ou nouveaux clients).
Interroger le modèle sur un client d'entraînement n'apporte rien : il connaît
déjà la réponse.

La chaîne qui garantit ça :

| Étape | Ce qui est enregistré | Où |
|---|---|---|
| 1. Découpage (notebook 01, `DataSplitPipeline`) | `split_id` = empreinte des `user_id` de chaque côté, et les tailles | `data/raw/split_manifest.json`, à côté de `train.csv` / `test.csv` (et dans `data/processed/` pour les features) |
| 2. Publication du modèle (notebook 06) | `split_id` et la **liste exacte** des `user_id` vus en train et en test | `artifacts/models/<version>/split.json`, et `split_id` dans `metadata.json` |
| 3. Chargement en base (`make db-load`) | le découpage et le côté de chaque demande, la version du modèle | `data_split`, `data_split_assignment`, `model_version` |
| 4. Scoring (sprint 6) | toute prédiction sur une demande d'entraînement est **refusée par la base** | déclencheur `prediction_unseen_only` |

**Un réentraînement ne casse rien.** Un nouveau découpage donne un nouveau
`split_id` et le nouveau modèle a sa propre ligne dans `model_version`. Les
anciens découpages restent en base : on sait toujours quels clients la v1 a vus,
même après la v2. L'empreinte ne dépend pas de l'ordre des lignes, et un seul
client qui change de côté la change.

**Le modèle approuvé actuel** (`2026-12-08_222133`) a son `split.json` : il a
appris sur les 9 307 demandes du découpage `049a36aebb222597`, et ne score que
les 1 038 autres. L'ancien modèle (`2026-08-28_131115`), publié avant ce
mécanisme, reste sur disque mais n'est pas en base : on ne sait pas quels
clients il a vus.

## 6. Rôles et droits

| Rôle | Usage | Droits |
|---|---|---|
| `bnpl_owner` | migrations, chargement des données, services | propriétaire du schéma `bnpl` |
| `agent_readonly` | agents (sprint 10 et suivants) | **lecture des 4 vues ci-dessous, rien d'autre** |

L'agent ne lit aucune table. Il lit quatre vues (migration `0003`), qui
s'exécutent avec les droits de leur propriétaire :

| Vue | Une ligne = | Contenu |
|---|---|---|
| `v_customer_masked` | client | email masqué (`i***@example.com`), empreinte SHA-256 de l'email pour retrouver un client, ville, pays, canal. Ni nom, ni téléphone, ni email complet. |
| `v_application_features` | demande | ce que lit le modèle, avec les noms de colonnes du dataset ; rien de postérieur à la demande |
| `v_portfolio` | demande | pays, catégorie, marchand, montant, résultat observé, dernière prédiction, dernier contact |
| `v_matured_predictions` | prédiction | les prédictions dont le résultat est connu, pour comparer prévu et observé |

Pour l'agent, `search_path` vaut `bnpl` : il écrit `v_portfolio`, sans préfixe.
Chaque colonne, les jointures, les métriques (`default_rate`, `expected_loss`…),
les pièges et les questions de référence sont décrits dans
[configs/semantic_layer.yaml](../../configs/semantic_layer.yaml).

Les tests vérifient que `agent_readonly` lit les vues et rien d'autre (ni
`customer`, ni écriture, ni création de table), qu'aucun email, nom ou téléphone
n'apparaît dans les vues, que `semantic_layer.yaml` décrit exactement leurs
colonnes, et que les questions de référence donnent les réponses attendues.

## 7. Exemple : de l'email au risque

Pour répondre à « ce client est-il à risque, et pourquoi ? », les jointures
suivent les flèches de l'image :

```text
customer (email) ──► application ──► prediction ──► explanation
        │                 │
        ▼                 ▼
     country          merchant ──► product_category
```

Les questions de référence de l'agent, écrites sur les vues, sont dans
[configs/semantic_layer.yaml](../../configs/semantic_layer.yaml) (`examples`).

## 8. Faire évoluer la base

1. Modifier `src/bnpl_credit_risk/data_platform/models.py`.
2. Générer la migration avec le numéro suivant :
   `poetry run alembic revision --autogenerate --rev-id 0003 -m "ce qu'elle fait"`
   (fichier `0003_ce_qu_elle_fait.py`), puis la relire. Alembic ne détecte pas tout, par exemple un renommage de colonne.
3. Appliquer : `make db-migrate`.
4. Si une table est ajoutée, lui donner une place dans `LAYOUT`
   (`data_platform/diagram.py`), puis `make db-diagram`. Sans cela, la
   génération de l'image échoue en nommant la table manquante.
5. `make ci` : un test vérifie que les modèles et les migrations sont identiques.

## 9. Remplir la base

```bash
make db-up && make db-migrate   # une fois
make db-load                    # relançable à volonté
```

`make db-load` (`data_platform/ingestion.py`) :

1. lit **tout** `data/raw/BNPL_CreditRisk_Dataset.csv`, le nettoie et le valide
   avec le contrat de données ; une ligne invalide est écartée, avec sa raison ;
2. génère les données inventées et répartit les colonnes :
   `customer_profile` et `application` (connu à la demande), `loan_outcome`
   (connu après, daté de la dernière échéance) ;
3. n'insère que les lignes absentes : relancer ne change aucun compte ;
4. enregistre le découpage actuel (`train.csv` / `test.csv`) et, s'il a un
   `split.json`, le modèle approuvé ;
5. écrit `data/reports/ingestion_report.json` : lignes lues, acceptées,
   rejetées et raisons, lignes insérées et comptes par table.

Résultat actuel : 10 345 demandes, 77 355 échéances, découpage
`049a36aebb222597` (9 307 train / 1 038 test). Le modèle approuvé n'est pas
enregistré tant qu'il n'est pas republié (section 5).

## 10. Scorer depuis la base

```bash
make db-score   # relançable : ne score que ce qui ne l'a pas encore été
```

`make db-score` (`data_platform/scoring.py`) :

1. charge le modèle approuvé (`artifacts/models/latest.json`) et vérifie qu'il est
   en base (`model_version`) : sinon il refuse, car on ne saurait pas quels
   clients il a vus. Il faut alors le republier (notebooks 05-06) puis
   `make db-load` ;
2. lit les colonnes brutes dans `v_application_features`, **sans recalcul en
   SQL**, pour les demandes que le modèle n'a jamais vues et qu'il n'a pas
   encore scorées ;
3. les score par **le même chemin que le scoring batch des CSV**
   (`BatchPredictor.score_frame` : nettoyage, retrait des fuites, validation,
   modèle) ; un test vérifie que les probabilités sont identiques au bit près ;
4. écrit dans `prediction` : PD, décision (`reject` si PD ≥ seuil, sinon
   `approve`), seuil et version du modèle ;
5. affiche la calibration du modèle sur les prédictions dont le résultat est
   connu (`v_matured_predictions`) : PD moyenne, taux de défaut observé et ECE.

## 11. Expliquer les prédictions

```bash
make db-explain   # relançable : n'explique que les prédictions qui ne le sont pas encore
```

`make db-explain` (`data_platform/explanations.py`) calcule les contributions SHAP
natives du modèle approuvé (`explain/shap_explainer.py`, sans nouvelle
dépendance) et range les 5 plus fortes de chaque prédiction dans `explanation`
(`method = 'shap'`, `rank` 1 à 5). Avant d'écrire, il vérifie que valeur de base +
contributions redonnent la PD stockée ; sinon il refuse.

Le module `explain` fournit aussi, pour l'agent explicabilité : les phrases
lisibles (3 à 5, la dernière rappelant qu'une contribution n'est pas une cause),
le contrefactuel limité au montant et au nombre d'échéances (jamais l'âge ni le
pays), l'importance par permutation, les interactions SHAP, les courbes ICE et
la dépendance partielle, et l'accord des méthodes sur le top 3. Démonstration :
[notebooks/agents/explainability_agent/01_explanations.ipynb](../../notebooks/agents/explainability_agent/01_explanations.ipynb).

**Constat sur le modèle actuel** : le score de crédit porte l'essentiel de la PD
et le montant la fait à peine bouger ; le nombre d'échéances n'est pas une
variable du modèle. Sur 785 demandes au-dessus du seuil, une seule passe
dessous en réduisant le montant. L'agent devra le dire, et non inventer un
levier.

`explanation` n'est pas encore lisible par `agent_readonly` : l'agent
explicabilité y accédera par ses outils (sprint 12).

## 12. Analyses de portefeuille et campagnes

`data_platform/analytics.py` expose trois outils pour l'agent décision. Ils
lisent **seulement les vues**, avec le rôle `agent_readonly`, et appellent les
fonctions métier du notebook 07 (`evaluation/business_value.py`) sans les
réécrire. Chacun renvoie les chiffres, les hypothèses, la version du modèle, les
vues lues et des notes de lecture.

| Outil | Ce qu'il calcule |
|---|---|
| `portfolio_forecast` | Le P&L prévu des demandes scorées avec la politique du notebook 07 (« Expected profit > 0 ») : **identique au tableau *Forecast* du notebook 07** (171 prêts approuvés, 22 039,96 de profit net pour le modèle actuel) |
| `segment_analysis(by, filters)` | Par groupe (pays, catégorie, marchand, échéances, emploi, décision) : PD moyenne et dispersion, défaut observé, exposition, perte attendue, profit attendu, taux d'approbation. Toute autre colonne est refusée. |
| `simulate_campaign(targets, uplift, cost_per_contact)` | Gain attendu d'une relance si elle baisse la PD de `uplift`, intervalle à 90 %, probabilité de perte, sensibilité à 5 / 15 / 30 %, et un groupe témoin tiré au hasard (10 %) |

Démonstration :
[notebooks/agents/decision_agent/01_portfolio_and_campaigns.ipynb](../../notebooks/agents/decision_agent/01_portfolio_and_campaigns.ipynb).

## 13. Surveillance du modèle

`make db-monitor` (`data_platform/monitoring.py`) mesure le modèle approuvé sur
les prêts dont on connaît l'issue, **cohorte par cohorte** (mois de la demande).
Une cohorte n'est mesurée que lorsque **tous** ses prêts ont atteint leur
dernière échéance (`observed_at`) à la date `as_of` : dans une cohorte en cours,
on ne connaîtrait que les prêts courts, ce qui fausserait tout. Une date `as_of`
passée rejoue ce que le rapport aurait dit ce jour-là.

| Mesure | Contre quoi | Alerte (`configs/data.yaml`) |
|---|---|---|
| ROC-AUC, KS | — | ROC-AUC < `monitoring.min_roc_auc` (0,65) |
| Erreur de calibration (ECE) | PD prédite contre défaut observé | > `monitoring.max_ece` (0,10) |
| Perte réalisée / perte prédite | Σ PD × perte contre Σ défaut × perte | écart > `monitoring.max_loss_gap` (25 %) |
| PSI de chaque variable | Lignes d'entraînement du modèle | ≥ `drift.critical_psi` (0,25) |

Une cohorte de moins de `monitoring.min_cohort_size` (100) prêts est mesurée mais
ne déclenche pas d'alerte : à cette taille, les écarts sont du bruit. Une alerte
demande une revue humaine ; **elle ne réentraîne jamais le modèle**.

Le rapport est écrit dans la table `monitoring_report` (une ligne par cohorte ;
relancer le même jour remplace le rapport du jour) et dans MLflow (un run
« monitoring … » par rapport, avec une métrique par cohorte et le rapport en
JSON). Pour le modèle actuel : 2 cohortes mûres (novembre et décembre 2024),
ROC-AUC 0,733 et 0,732, ECE 0,03, perte réalisée à moins de 2 % de la perte
prédite, aucune variable en dérive, aucune alerte.

Démonstration :
[notebooks/agents/monitoring/01_model_monitoring.ipynb](../../notebooks/agents/monitoring/01_model_monitoring.ipynb).

## 14. Journal des agents

Chaque appel d'outil d'un agent écrit une ligne dans `audit_log` : qui a posé la
question, laquelle, quel agent, quel outil avec quels arguments, la requête SQL
exécutée et la version du modèle utilisée. La ligne est écrite avec le rôle
propriétaire (`agent/audit.py`) : l'agent, qui travaille avec `agent_readonly`,
ne peut ni écrire ni effacer son propre journal. Un appel qui échoue est journalisé
aussi.

Le reste de l'échange (prompt et sa version, appels au modèle, tokens, latence,
coût) est une trace MLflow par question, dans l'expérience `bnpl_credit_risk`
(décision D25).

## 15. Agent SQL

`agent/sql_agent.py` répond aux questions d'exploration en écrivant lui-même
ses requêtes. Il a trois outils : `list_tables` (les vues et leur description),
`describe_table` (colonnes, types et descriptions d'une vue) et `run_select` (une
requête SELECT). Son prompt contient la couche sémantique
(`configs/semantic_layer.yaml`), qui fait donc partie de la version du prompt.

| Garde-fou | Où | Ce qu'il arrête |
|---|---|---|
| Rôle `agent_readonly` | Base | Toute écriture, toute table hors des 4 vues |
| Transaction en lecture seule | Base | Une écriture cachée dans un SELECT (`WITH … DELETE`) |
| `statement_timeout` 5 s | Base | Une requête trop longue |
| 200 lignes au plus (`truncated`) | Outil | Un résultat trop long pour le modèle |
| Une seule instruction SELECT / WITH | Outil | Donne au modèle une erreur claire ; ne protège rien à lui seul |

Évaluation : 20 questions de référence (`tests/agent/sql_eval.yaml`), chacune avec
la requête qui y répond. On compare les **résultats** de la dernière requête de
l'agent avec ceux de la référence, pas le texte SQL ; l'agent doit en réussir au
moins 90 %. L'évaluation appelle l'API Claude et ne tourne que sur demande :
`BNPL_RUN_AGENT_EVAL=1 poetry run python -m pytest tests/agent -s --no-cov`.

Démonstration :
[notebooks/agents/sql_agent/02_sql_agent.ipynb](../../notebooks/agents/sql_agent/02_sql_agent.ipynb).
