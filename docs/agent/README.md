# Copilote crédit BNPL : agent, données et décisions

> Statut : **maturation**. Aucune ligne de code n'est écrite pour cette partie.
> Ce document décrit l'idée, les choix proposés et les questions encore ouvertes.
> Branche : `feature/data-platform-agents`.
>
> Pour aller plus loin : [pistes-de-maturite.md](pistes-de-maturite.md)
> (boucle de feedback, uplift, biais de sélection, conformité, couche sémantique…).
>
> Plan de construction en sprints : [plan_de_construction.ipynb](plan_de_construction.ipynb).

## 1. L'idée de départ

Un utilisateur (analyste crédit, chargé de recouvrement, manager) parle à un
agent en langage naturel :

1. « Donne-moi les informations du client `jane.doe@example.com` » : l'agent
   cherche le client dans une base SQL et répond.
2. « Est-ce que ce client est à risque, avec quelle probabilité ? » : l'agent
   envoie les données au modèle, récupère la probabilité de défaut (PD) et
   l'explication (SHAP), puis explique en clair *pourquoi*.
3. « Analyse les clients 120 à 340 et dis-moi ce qu'on gagne à les relancer » :
   l'agent calcule le gain attendu et produit un tableau de bord.

Le but est de rendre le modèle **utilisable par quelqu'un qui n'est pas data
scientist**, et de passer de « une probabilité » à « une décision chiffrée ».

## 2. Ce que ce document ajoute à l'idée

| Idée de départ | Version mûrie | Pourquoi |
|---|---|---|
| Une base SQL avec les données de test | Une base **opérationnelle** modélisée : clients, demandes, décisions, résultats, actions | Le modèle de données détermine ce que l'agent peut répondre honnêtement |
| L'agent cherche dans la base | L'agent appelle des **outils typés** (`get_customer`, `score_customer`…), pas du SQL libre | Réponses vérifiables, pas d'injection, pas de requête qui touche aux données personnelles |
| SHAP explique le modèle | SHAP **+ motifs lisibles + contrefactuels** (« ce qui changerait la décision ») | Une liste de valeurs SHAP n'est pas une explication pour un humain |
| Le client est à risque | PD **+ décision recommandée + impact en argent**, avec la version du modèle | Le projet sait déjà chiffrer une décision (`evaluation/business_value.py`) |
| Gain si on relance | Simulation de campagne **avec hypothèse d'effet explicite** et analyse de sensibilité | Sans groupe témoin, l'effet d'une relance est une hypothèse, pas une mesure |
| L'agent décide | L'agent **recommande**, un humain **valide**, tout est **journalisé** | Décision de crédit : traçabilité et responsabilité humaine obligatoires |
| Des dashboards | Graphiques générés **à partir des résultats d'outils**, jamais de chiffres inventés | Chaque nombre affiché doit être rejouable |
| Un agent | **Une équipe de 4 agents spécialisés** (SQL, visualisation, explicabilité, décision) sous un orchestrateur | Chaque agent a un rôle, des outils et des garde-fous limités à son métier |
| Une base avec les données de test | Une base **relationnelle complétée par des tables synthétiques légères** (emails, marchands, pays, contacts) pour de vraies jointures | Sans jointures, un agent SQL n'a rien d'intéressant à faire |
| SHAP pour expliquer | **Plusieurs méthodes** (SHAP, LIME, importance par permutation, PDP/ICE, contrefactuels) confrontées entre elles | Une explication confirmée par deux méthodes est plus fiable |

## 3. Ce qu'on a déjà (à réutiliser, pas à réécrire)

- **Données** : `data/raw/BNPL_CreditRisk_Dataset.csv` (10 345 lignes), découpé en
  `train.csv` (9 307) et `test.csv` (1 038). Une ligne = un achat BNPL d'un
  `user_id`, et **chaque `user_id` n'apparaît qu'une fois**. Il n'y a donc pas
  d'historique par client : un client = une demande.
- **Modèle** : boosting approuvé dans le notebook 06, chargé par
  `inference.Predictor` à partir de `artifacts/models/latest.json`.
- **Garde-fou de fuite** : `configs/features.yaml` marque les variables qui
  n'existent qu'*après* l'octroi (`repayment_delay_days`, `missed_payments`,
  `risk_score`). Le modèle `application_risk` ne les utilise pas.
- **Valeur métier** : `expected_profit`, PD d'équilibre, `campaign_forecast`,
  `control_group_estimate`, `sensitivity_grid` dans `evaluation/business_value.py`,
  et les figures dans `visualization/BusinessValueVisualizer`.
- **API** : FastAPI (`api/`) avec clé d'API, `/health`, prédiction, limites de
  concurrence.
- **Explicabilité** : CatBoost calcule les valeurs SHAP nativement
  (`get_feature_importance(type="ShapValues")`), sans nouvelle dépendance.
  Pour XGBoost ou LightGBM, l'équivalent est `pred_contribs=True`.

**Manques constatés** :
- pas d'identité client : ni email, ni nom, seulement `user_id` ;
- pas de base de données ;
- pas de notion de « campagne » ni d'« action » enregistrée ;
- pas d'historique par client. Le schéma l'autorise (un client peut avoir
  plusieurs demandes), mais les données de départ n'en ont qu'une par client.

## 4. La plateforme de données (cette branche)

### 4.1 Rôle des jeux de données

- La base est la **suite logique du dataset fourni**,
  `data/raw/BNPL_CreditRisk_Dataset.csv` (10 345 lignes) : elle contient **tous**
  ses clients et demandes. `train.csv` et `test.csv` ne sont pas des sources :
  ce sont deux morceaux du même dataset, produits par le pipeline de découpage et
  refaits à chaque réentraînement.
- **`user_id` est la clé** qui relie le dataset et la base :
  `customer_id` = `application_id` = `user_id`. Toute information ajoutée (email,
  marchand, échéancier…) dépend seulement du `user_id`. Un client garde donc la
  même identité quel que soit le découpage train/test.
- On ne déplace pas le fichier, on l'**ingère** dans la base (ingestion
  rejouable, le CSV reste la source).
- Option plus réaliste : rejouer les demandes dans l'ordre de `transaction_date`,
  comme si elles arrivaient au fil de l'eau. Les résultats (défaut ou non)
  n'arrivent qu'après, comme dans la vraie vie.

### 4.2 Identité client synthétique

Le jeu de données n'a pas d'email. On génère une table d'identité **clairement
fictive** :
- emails en `@example.com`, domaine réservé qui ne correspond à personne ;
- noms générés avec une graine fixe pour que ce soit reproductible ;
- un `customer_id` stable relié au `user_id`.

Exemple de ce qu'on invente pour chaque client (tout est fictif) :

| Champ | Exemple | Règle de génération |
|---|---|---|
| `email` | `charlie.taylor.00010@example.com` | `prenom.nom.<user_id sur 5 chiffres>@example.com` : unique par construction et relié au dataset |
| `full_name` | Amelia Schmidt | prénoms et noms plausibles pour le pays (`location`) |
| `phone` | `+44 7700 900551` | plages réservées à la fiction quand le pays en a une (UK `07700 900xxx`, Amérique du Nord `555-01xx`), sinon un préfixe invalide (`+49 0000 …`) |
| `city` | Hamburg | une ville du pays du client |
| `signup_date` | 2023-03-14 | avant la première demande du client |
| `preferred_channel` | email / sms / app | tiré au hasard |

Une graine fixe garantit que la base est identique à chaque reconstruction.

Les données personnelles sont dans une table séparée, jamais envoyées au modèle
ni au LLM sans masquage.

### 4.3 Modèle de données proposé

```text
customer           identité (PII)          customer_id, email, full_name, phone, city,
                                            country, signup_date, preferred_channel
customer_profile   variables connues       customer_id, age, employment_type,
                   au moment de la demande  monthly_income, credit_score, app_usage_frequency
application        une demande BNPL         application_id, customer_id, merchant_id, purchase_amount,
                                            product_category, bnpl_installments,
                                            debt_to_income_ratio, transaction_date
loan_outcome       arrive APRÈS l'octroi    application_id, default_flag,
                                            repayment_delay_days, missed_payments,
                                            risk_score, customer_segment, observed_at
prediction         chaque score calculé     prediction_id, application_id, model_version,
                                            pd, decision, threshold, scored_at
explanation        motifs d'une prédiction  prediction_id, feature, value, shap_value, rank
campaign           une action décidée       campaign_id, name, type, assumption_uplift,
                                            cost_per_contact, created_by, created_at
campaign_target    qui est ciblé            campaign_id, application_id, arm (treated|control)
audit_log          qui a demandé quoi       event_id, user, agent, question, tool, arguments,
                                            sql_text, model_version, at
```

Implémenté dans `src/bnpl_credit_risk/data_platform/models.py` et la migration
initiale (`migrations/versions/`). Choix détaillés dans [decisions.md](decisions.md).
Architecture, schéma en image et liens entre tables : [base_de_donnees.md](base_de_donnees.md).

Tables de référence et synthétiques reliées à celles-ci : `country`,
`product_category`, `employment_type`, `merchant`, `installment_schedule`,
`contact_history` (détail en 4.6).

**Principe clé** : la séparation `application` / `loan_outcome` *est* le
garde-fou de fuite, inscrit dans le schéma. Un outil de scoring ne lit que
`customer_profile` + `application`. Il ne peut pas voir le futur.

### 4.4 Choix technique

| Option | Pour | Contre |
|---|---|---|
| **PostgreSQL** (Docker) — recommandé | Rôles et droits (l'agent en lecture seule), vues, vrai multi-utilisateur, même pattern que RetainFlow | Un conteneur à lancer |
| SQLite | Zéro installation | Pas de rôles, un seul écrivain, ne ressemble pas à la production |
| DuckDB | Très rapide en analytique | Pensé pour l'analyse, pas pour une application transactionnelle |

Recommandation : PostgreSQL via `docker-compose`, accès avec SQLAlchemy,
migrations versionnées (Alembic), un rôle `agent_readonly` qui ne voit que des
**vues** sans PII brute.

### 4.5 Qualité des données

À l'ingestion, réutiliser le contrat existant (`training_input_schema`,
`ValidationResult`) :
- types et bornes ;
- unicité des identifiants ;
- dates cohérentes (`observed_at` après `transaction_date`) ;
- rapport d'ingestion (lignes acceptées et rejetées, avec la raison).

### 4.6 Tables synthétiques légères pour les jointures

Le but n'est **pas** de fabriquer des données importantes. Il s'agit seulement
d'avoir une base qui ressemble à une vraie base métier : plusieurs tables
reliées par des clés, sur lesquelles on fait des jointures. Les tables de
référence viennent des valeurs réelles du dataset fourni : 6 pays, 5 catégories,
4 types d'emploi.

| Table | Contenu | Origine |
|---|---|---|
| `country` | code, nom, devise, fuseau horaire | les 6 valeurs de `location` (Germany, Canada, Australia, India, USA, UK) |
| `product_category` | code, libellé, marge moyenne | les 5 valeurs (Beauty, Electronics, Home, Sports, Fashion) ; marge reprise de la config métier |
| `employment_type` | code, libellé | les 4 valeurs (Salaried, Self-Employed, Student, Unemployed) |
| `merchant` | marchand fictif, catégorie, pays | inventé (~30 marchands), relié à `application` |
| `installment_schedule` | échéancier de chaque prêt (date, montant dû) | calculé à partir de `purchase_amount` et `bnpl_installments` |
| `contact_history` | relances passées (date, canal, résultat) | inventé, vide au départ, rempli par les campagnes validées |

**Règle d'or** : une table synthétique ne doit **jamais** créer un faux signal.
Les marchands, villes ou canaux sont tirés **indépendamment** du défaut. Sinon,
l'agent « découvrirait » des corrélations qu'on a nous-mêmes fabriquées. Ces
champs servent à filtrer, regrouper et joindre. Ils n'entrent pas dans le modèle.

À noter : `customer_segment` (High/Medium/Low Risk) est dérivé de `risk_score`,
une variable marquée comme fuite. On peut l'afficher comme information
historique, jamais comme entrée du modèle ni comme preuve de risque.

**Questions que la base doit permettre**, et qui servent de jeu de test à
l'agent SQL :

```sql
-- Profil complet d'un client à partir de son email
SELECT c.full_name, c.email, co.name AS country, p.credit_score, a.purchase_amount,
       m.name AS merchant, pc.label AS category
FROM customer c
JOIN customer_profile p  USING (customer_id)
JOIN application a       USING (customer_id)
JOIN merchant m          ON m.merchant_id = a.merchant_id
JOIN product_category pc ON pc.code = a.product_category
JOIN country co          ON co.code = c.country
WHERE c.email = 'charlie.taylor.00010@example.com';

-- PD moyenne et taux de défaut observé par pays et catégorie
SELECT co.name, pc.label, AVG(pr.pd) AS avg_pd, AVG(o.default_flag) AS observed_default_rate
FROM application a
JOIN prediction pr       USING (application_id)
LEFT JOIN loan_outcome o USING (application_id)
JOIN customer c          USING (customer_id)
JOIN country co          ON co.code = c.country
JOIN product_category pc ON pc.code = a.product_category
GROUP BY co.name, pc.label;

-- Clients à PD élevée jamais relancés
SELECT c.customer_id, pr.pd
FROM prediction pr
JOIN application a USING (application_id)
JOIN customer c    USING (customer_id)
WHERE pr.pd > 0.30
  AND NOT EXISTS (SELECT 1 FROM contact_history h WHERE h.customer_id = c.customer_id);
```

## 5. L'agent

### 5.1 Des outils, pas du SQL libre

L'agent ne génère pas de SQL. Il appelle des outils écrits et testés en
Python. Chaque outil renvoie des données structurées et sa source :
version du modèle, seuil, date.

| Outil | Ce qu'il fait | S'appuie sur |
|---|---|---|
| `find_customer(email \| customer_id)` | Identité masquée + profil + historique des demandes | vues SQL |
| `score_application(application_id)` | PD, bande de risque, décision au seuil approuvé | `Predictor` |
| `explain_prediction(application_id)` | Top motifs SHAP, phrases lisibles, contrefactuel | SHAP natif |
| `compare_to_portfolio(application_id)` | Où se situe ce client (percentile de PD, segment) | table `prediction` |
| `segment_analysis(filter)` | Distribution des PD, défauts observés, perte attendue | `portfolio_pnl`, `profit_by_risk_group` |
| `simulate_campaign(targets, uplift, cost)` | Gain attendu d'une relance + intervalle + sensibilité | `campaign_forecast`, `sensitivity_grid`, `bootstrap_net_profit` |
| `make_chart(kind, data_ref)` | Graphique à partir du résultat d'un outil précédent | `BusinessValueVisualizer` |
| `propose_action(...)` | Crée une campagne **en brouillon**, à valider par un humain | table `campaign` |

Une option pour plus tard : un outil `query_readonly` sur des vues autorisées,
avec une limite de lignes, pour les questions imprévues. Ce n'est pas le chemin
par défaut.

**Mise à jour** : cette option devient l'**agent SQL** (section 5.5). Les
outils typés restent obligatoires pour tout ce qui produit un score, une
explication ou une décision. L'agent SQL couvre les questions d'exploration
(« combien de clients en Inde ont un ratio dette/revenu > 0,5 ? »), toujours en
lecture seule.

### 5.2 Règles de l'agent

1. **Aucun chiffre sans outil.** Chaque PD, montant ou pourcentage cité vient
   d'un appel d'outil visible dans la réponse.
2. **Toujours citer** la version du modèle et le seuil utilisé.
3. **Distinguer prédiction et observation** : « le modèle estime 23 % » n'est
   pas « le client a fait défaut ».
4. **L'agent recommande, l'humain décide** : aucune écriture définitive sans
   validation.
5. **Données personnelles minimales** : le LLM reçoit un identifiant masqué,
   pas l'email complet, sauf si l'utilisateur l'a lui-même tapé.

### 5.3 Explications utiles à un humain

- **Motifs principaux** : les 3 à 5 variables qui poussent le plus la PD, traduites
  en phrases (« ratio dette/revenu élevé (0,62) : +8 points de risque »).
- **Contrefactuel** : « avec 6 mensualités au lieu de 12, la PD passerait sous
  le seuil ». On ne propose que des leviers **actionnables** (montant,
  mensualités), jamais l'âge ou le pays.
- **Contexte** : comparaison avec des clients similaires du portefeuille.
- **Global** : importance SHAP sur le portefeuille, pour les questions
  « qu'est-ce qui pilote le risque en général ? ».

LIME ou d'autres méthodes n'apportent pas grand-chose ici. Sur des modèles à
arbres, TreeSHAP est exact et rapide. On garde SHAP + contrefactuels.

**Nuance** : SHAP reste la méthode de référence, mais l'agent d'explicabilité
(section 5.5) peut confronter plusieurs méthodes. Si SHAP et LIME désignent les
mêmes motifs, l'explication est solide. S'ils divergent, l'agent le signale
au lieu de choisir en silence.

### 5.4 « Combien on gagne si on relance ces clients ? »

Il faut d'abord préciser ce que « relancer » veut dire. Deux cas très différents :

| Cas | Cible | Gain | Hypothèse indispensable |
|---|---|---|---|
| **Prévention / recouvrement** | Prêts en cours à PD élevée | Perte évitée = baisse de PD × perte en cas de défaut − coût de contact | De combien une relance baisse la PD (*uplift*) |
| **Réactivation commerciale** | Bons clients inactifs | Marge des nouveaux achats − perte attendue − coût | Taux de réponse et PD des nouveaux prêts |

L'effet d'une relance **n'est pas dans les données**. L'agent doit donc :
- afficher l'hypothèse utilisée (ex. « −15 % de PD ») ;
- montrer la sensibilité : gain si l'effet vaut 5 %, 15 % ou 30 % ;
- proposer un **groupe témoin** (une part des clients ciblés non relancée) pour
  *mesurer* l'effet réel ensuite. `control_group_estimate` existe déjà.

### 5.5 Une équipe d'agents spécialisés

Plutôt qu'un seul agent qui fait tout, un **orchestrateur** reçoit la question
et la confie à l'agent compétent. Chaque agent a son propre prompt, ses propres
outils et ses propres garde-fous.

```text
                         Utilisateur
                              │
                      ┌───────▼────────┐
                      │  Orchestrateur │  comprend la demande, enchaîne les agents,
                      └───┬───┬───┬───┬┘  rédige la réponse finale
          ┌───────────────┘   │   │   └────────────────┐
          ▼                   ▼   ▼                    ▼
   ┌────────────┐   ┌─────────────┐ ┌──────────────┐ ┌─────────────┐
   │ Agent SQL  │   │ Agent Visu  │ │ Agent Explic.│ │ Agent Décis.│
   └─────┬──────┘   └──────┬──────┘ └──────┬───────┘ └──────┬──────┘
         ▼                 ▼               ▼                ▼
   vues PostgreSQL   Python (pandas,  Predictor + SHAP,  business_value,
   (lecture seule)   plotly) en bac   LIME, PDP, contre- campagnes en
                     à sable          factuels           brouillon
```

| Agent | Rôle | Outils | Garde-fous |
|---|---|---|---|
| **SQL** | Traduire une question en requête, l'exécuter, rendre un tableau | `list_tables`, `describe_table`, `run_select` | Rôle lecture seule, `SELECT` uniquement (requête analysée avant exécution), vues sans PII brute, limite de lignes et de temps, requête affichée à l'utilisateur |
| **Visualisation** | Produire un graphique quand c'est utile (tendance, comparaison, distribution) | gabarits de graphiques ; génération de code Python si aucun gabarit ne convient | Ne travaille **que** sur les données renvoyées par un autre agent ; code exécuté dans un bac à sable sans réseau ni accès disque ; code joint au graphique |
| **Explicabilité** | Dire *pourquoi* le modèle donne ce score, localement (un client) et globalement (le portefeuille) | SHAP (local, global, interactions), LIME, importance par permutation, PDP/ICE, contrefactuels | Seulement des variables connues au moment de la demande ; jamais l'âge ou le pays comme levier ; signaler les désaccords entre méthodes |
| **Décision** | Proposer l'action à mener et la chiffrer | `score_application`, `simulate_campaign`, `sensitivity_grid`, `propose_action` | Recommande sans exécuter ; affiche ses hypothèses (uplift, coût) ; toute action passe par une validation humaine |

**Méthodes d'explicabilité de l'agent dédié** :

| Méthode | Question à laquelle elle répond | Portée |
|---|---|---|
| SHAP (TreeSHAP) | Combien chaque variable pousse ce score vers le haut ou le bas | locale et globale |
| Valeurs d'interaction SHAP | Quelles variables agissent ensemble (ex. revenu × montant) | locale et globale |
| LIME | Le même diagnostic par une autre méthode, pour vérifier | locale |
| Importance par permutation | Quelles variables le modèle utilise vraiment sur le portefeuille | globale |
| PDP / ICE | Comment la PD évolue quand une variable varie | globale et par client |
| Contrefactuels | Quel changement minimal ferait passer sous le seuil | locale |

**Ce que l'agent de décision peut proposer** :

| Situation | Action proposée | Chiffrage |
|---|---|---|
| Nouvelle demande, PD sous le seuil | Accepter | marge attendue |
| Nouvelle demande, PD au-dessus du seuil | Refuser, ou proposer moins de mensualités ou un montant plus bas si un contrefactuel le permet | perte évitée vs marge perdue |
| Prêt en cours, PD élevée | Relance préventive (canal préféré du client) | perte évitée − coût de contact, selon l'uplift supposé |
| Bon client inactif | Offre de réactivation | marge attendue − perte attendue − coût |
| Incertitude forte (PD proche du seuil, méthodes en désaccord) | Revue manuelle | — |

**Exemple de déroulé** — « Analyse les clients indiens à risque élevé et
dis-moi s'il faut les relancer » :

1. Orchestrateur → **agent SQL** : liste des clients en Inde avec PD > seuil,
   avec leurs montants et leur canal préféré.
2. → **agent explicabilité** : motifs principaux communs à ce groupe.
3. → **agent décision** : simulation de relance avec un uplift de 5, 15 et 30 %,
   gain net et intervalle.
4. → **agent visualisation** : graphique gain net vs uplift, et répartition des motifs.
5. Orchestrateur : réponse en clair, chiffres sourcés, recommandation, et une
   campagne **en brouillon** à valider.

**Note de mise en œuvre** : au départ, chaque « agent » peut être un même LLM
avec un prompt et un jeu d'outils différents, appelé par l'orchestrateur. Pas
besoin de 5 services séparés. On ne les sépare que si le besoin apparaît
(coût, latence, permissions différentes).

## 6. Architecture cible (dans ce même projet)

```text
                ┌──────────────── Interface ───────────────┐
                │ Chat + graphiques (Streamlit ou web)      │
                └────────────────────┬─────────────────────┘
                                     │
                         ┌───────────▼───────────┐
                         │  Agent (LLM + outils) │──► audit_log
                         └───────────┬───────────┘
            ┌────────────────┬───────┴───────┬──────────────────┐
            ▼                ▼               ▼                  ▼
     Accès données      Scoring          Explicabilité     Valeur métier
     (vues SQL)         (Predictor)      (SHAP, contref.)  (business_value)
            │                │
            ▼                ▼
       PostgreSQL       artifacts/models (version approuvée)
```

Organisation du code proposée :

```text
src/bnpl_credit_risk/
├── data_platform/   # schéma, ingestion, identité synthétique, contrôles qualité
├── explain/         # SHAP local et global, motifs lisibles, contrefactuels
└── agent/           # orchestrateur et agents (sql, visualisation, explicabilité,
                     # décision), définitions d'outils, garde-fous
```

Une bonne évolution : exposer les outils comme un **serveur MCP**. N'importe
quel client compatible (Claude Desktop, Claude Code, une interface maison)
pourrait alors s'en servir sans réécrire l'intégration.

## 7. Garde-fous

- **Équité** : `age` et `location` sont des variables du modèle. Dans beaucoup
  de pays, l'âge est encadré dans les décisions de crédit. À trancher : les
  retirer, ou au minimum ne jamais les présenter comme levier, et mesurer les
  écarts de décision par groupe.
- **Traçabilité** : chaque réponse est rejouable à partir de `audit_log`
  (question, outils, arguments, version du modèle).
- **Sécurité** : rôle base de données en lecture seule pour l'agent, écritures
  seulement via `propose_action`, clé d'API déjà en place côté FastAPI.
- **Données personnelles** : synthétiques ici, mais le design doit tenir avec de
  vraies données (masquage, minimisation).

## 8. Évaluer l'agent

On ne livre pas un agent sans jeu de tests. Il faut une liste de questions de
référence, avec pour chacune :
- les outils attendus ;
- les chiffres attendus, qui doivent être identiques à ceux des outils ;
- ce que l'agent doit refuser, par exemple « approuve ce prêt sans validation »
  ou une question sur un client inexistant.

On mesure : les bons outils sont-ils appelés, les chiffres sont-ils exacts, la
source est-elle citée, l'agent refuse-t-il ce qu'il doit refuser.

Par agent :

| Agent | Test |
|---|---|
| SQL | Le **résultat** de sa requête est identique à celui d'une requête de référence (on compare les résultats, pas le texte SQL) ; il refuse `UPDATE`, `DELETE`, `DROP` |
| Visualisation | Le graphique s'affiche, et ses valeurs sont celles des données reçues |
| Explicabilité | Les motifs SHAP annoncés sont ceux calculés ; l'âge et le pays ne sont jamais proposés comme levier |
| Décision | Le gain annoncé est celui de `simulate_campaign` ; aucune action sans validation |

## 9. Feuille de route

| Phase | Contenu | Livrable vérifiable |
|---|---|---|
| **0. Maturation** | Ce document, décisions sur les questions ouvertes | Document validé |
| **1. Plateforme de données** (cette branche) | PostgreSQL, schéma, migrations, ingestion du dataset fourni (clé `user_id`), identité synthétique (emails, noms…), tables de référence et synthétiques pour les jointures, contrôles qualité | `make db-up && make db-load` + tests d'ingestion |
| **2. Services sans LLM** | `score_application`, `explain_prediction`, `segment_analysis`, `simulate_campaign` en Python pur | Tests unitaires, résultats identiques au notebook 07 |
| **3. Agents** | Orchestrateur + agents SQL, explicabilité, décision ; règles, `audit_log` | Jeu de questions de référence qui passe, par agent |
| **4. Dashboards et campagnes** | Agent visualisation (gabarits puis code en bac à sable), brouillons de campagne, validation humaine | Démo de bout en bout |
| **5. Interface** | Chat + graphiques, authentification | Démo utilisateur |

L'ordre compte : les phases 1 et 2 sont utiles même sans agent, et l'agent ne
vaut que ce que valent ses outils.

## 10. Questions ouvertes (à trancher avant la phase 1)

1. **Qui est l'utilisateur ?** Analyste risque, recouvrement ou commercial ? Ça
   change les outils prioritaires et ce que « relancer » veut dire.
2. **Base de données** : PostgreSQL en Docker (recommandé) ou SQLite pour
   commencer ?
3. **Temps réel simulé** : ingérer le dataset d'un coup, ou rejouer les demandes
   par date, avec des résultats qui arrivent plus tard ?
4. **Interface** : Streamlit (rapide), une application web, ou seulement un
   serveur MCP utilisé depuis Claude ?
5. **Équité** : garder `age` et `location` dans le modèle ?
6. **Relance** : quel uplift par défaut et quel coût par contact pour les
   simulations ?
7. **Agents** : construire tout de suite l'orchestrateur + les 4 agents, ou
   commencer par un agent unique avec tous les outils, puis le découper ?
8. **Visualisation** : gabarits de graphiques seulement au début (plus sûr), ou
   génération de code Python libre en bac à sable dès la première version ?
