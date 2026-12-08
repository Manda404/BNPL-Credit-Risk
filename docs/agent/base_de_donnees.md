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

**Pour l'analyse**, au sprint 5, des **vues** présenteront les données à plat,
façon étoile (ex. `v_portfolio` : une ligne par demande, avec pays, catégorie,
marchand et PD déjà joints). On garde ainsi l'intégrité de la base et la
simplicité des requêtes pour l'agent SQL, sans dupliquer les données.

## 2. Les 15 tables

Elles sont regroupées en 7 domaines, avec les mêmes couleurs que l'image.

| Domaine | Table | Une ligne = | Clé primaire | Lignes prévues après S3-S4 |
|---|---|---|---|---|
| Référentiels | `country` | un pays | `code` (ISO, ex. `DE`) | 6 |
| | `product_category` | une catégorie de produit | `code` (ex. `Electronics`) | 5 |
| | `employment_type` | un type d'emploi | `code` (ex. `Salaried`) | 4 |
| | `merchant` | un marchand fictif | `merchant_id` | 31 (30 + 1 ligne canari) |
| Client | `customer` | un client (identité synthétique : email, nom, téléphone…) | `customer_id` | 1 038 |
| | `customer_profile` | le profil d'un client au moment de sa demande | `customer_id` | 1 038 |
| Demande | `application` | une demande BNPL (achat en plusieurs fois) | `application_id` | 1 038 |
| | `installment_schedule` | une échéance d'un prêt | `application_id` + `installment_number` | 7 734 |
| Après l'octroi | `loan_outcome` | ce qui est arrivé au prêt (défaut, retards) | `application_id` | 1 038 |
| Sorties du modèle | `prediction` | un score calculé par une version du modèle | `prediction_id` | 0 au départ, remplie au sprint 6 |
| | `explanation` | un motif d'une prédiction, pour une méthode | `prediction_id` + `method` + `rank` | 0 au départ, remplie au sprint 7 |
| Campagnes | `campaign` | une campagne de relance ou de réactivation | `campaign_id` | 0 au départ |
| | `campaign_target` | un prêt ciblé par une campagne, relancé ou témoin | `campaign_id` + `application_id` | 0 au départ |
| | `contact_history` | un contact avec un client | `contact_id` | 0 au départ |
| Journal | `audit_log` | une action d'un utilisateur ou d'un agent | `event_id` | 0 au départ |

7 734 échéances = la somme des mensualités des 1 038 prêts (3, 6, 9 ou 12 chacun).

## 3. Les 16 liens entre tables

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

`audit_log` n'a volontairement aucun lien : le journal doit pouvoir tout
enregistrer, même une question sur un client qui n'existe pas.

## 4. Les règles inscrites dans la structure

| Règle | Comment la base l'impose |
|---|---|
| **Le scoring ne voit pas le futur** | Tout ce qui est connu après l'octroi (`default_flag`, retards, `risk_score`, `customer_segment`) est dans `loan_outcome`, séparé de `application`. Le scoring ne lit que `customer_profile` et `application`. |
| **Données personnelles isolées** | Email, nom, téléphone et ville ne sont que dans `customer`. Le modèle n'en a pas besoin ; l'agent n'y aura accès que par une vue masquée (sprint 5). |
| **Aucune campagne approuvée sans humain** | Contrainte `ck_campaign_approved_by_human` : statut `approved` ou `done` impossible sans `approved_by`. |
| **Une PD est une probabilité** | Contrainte `ck_prediction_pd_probability` : `pd` entre 0 et 1. |
| **Valeurs fermées** | Contraintes sur `decision` (`approve` / `reject` / `review`), `channel` (`email` / `sms` / `app`), `arm` (`treated` / `control`), `campaign_type`, `status`. |
| **Montants cohérents** | `purchase_amount > 0`, `bnpl_installments > 0`. |
| **Pas de doublon** | Email unique, nom de marchand unique, `source_user_id` unique (un client par `user_id` du CSV). |
| **Traçabilité du modèle** | Chaque `prediction` porte `model_version` et `threshold`. |

Toutes les contraintes ont un nom explicite (`pk_…`, `fk_…`, `ck_…`, `uq_…`,
`ix_…`), pour des migrations stables et des messages d'erreur lisibles.

## 5. Rôles et droits

| Rôle | Usage | Droits |
|---|---|---|
| `bnpl_owner` | migrations, chargement des données, services | propriétaire du schéma `bnpl` |
| `agent_readonly` | agents (sprint 10 et suivants) | **aucun** pour l'instant ; lecture des seules vues au sprint 5 |

Les tests vérifient que `agent_readonly` ne peut ni créer de table, ni lire
`customer`, ni écrire dans `audit_log`.

## 6. Exemple : de l'email au risque

Pour répondre à « ce client est-il à risque, et pourquoi ? », les jointures
suivent les flèches de l'image :

```text
customer (email) ──► application ──► prediction ──► explanation
        │                 │
        ▼                 ▼
     country          merchant ──► product_category
```

D'autres exemples de requêtes sont dans [README.md](README.md), section 4.6.

## 7. Faire évoluer la base

1. Modifier `src/bnpl_credit_risk/data_platform/models.py`.
2. Générer la migration : `poetry run alembic revision --autogenerate -m "…"`,
   puis la relire. Alembic ne détecte pas tout, par exemple un renommage de colonne.
3. Appliquer : `make db-migrate`.
4. Si une table est ajoutée, lui donner une place dans `LAYOUT`
   (`data_platform/diagram.py`), puis `make db-diagram`. Sans cela, la
   génération de l'image échoue en nommant la table manquante.
5. `make ci` : un test vérifie que les modèles et les migrations sont identiques.
