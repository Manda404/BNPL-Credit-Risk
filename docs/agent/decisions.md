# Décisions — plateforme de données et agents

Une ligne par décision, avec sa raison. Une décision « à confirmer » est une
proposition par défaut : elle ne bloque pas les sprints en cours et sera
tranchée avant le sprint indiqué.

## Prises (bloquent S1 à S5)

| # | Date | Sujet | Décision | Raison |
|---|---|---|---|---|
| D1 | 2026-12-08 | Base de données | **PostgreSQL 17** en Docker (`docker-compose.db.yml`) | Rôles et droits (agent en lecture seule), vues, multi-utilisateur ; même pattern que RetainFlow |
| D2 | 2026-12-08 | Port local | **55433**, lié à `127.0.0.1` uniquement | Propre au projet (RetainFlow utilise 55432), jamais exposé sur le réseau |
| D3 | 2026-12-08 | Rôles | `bnpl_owner` (propriétaire, migrations) et `agent_readonly` (aucun droit tant que les vues du sprint 5 n'existent pas) | L'agent ne doit jamais pouvoir écrire, ni lire les données personnelles brutes |
| D4 | 2026-12-08 | Schéma | Toutes les tables dans le schéma **`bnpl`** ; noms de tables et de colonnes en anglais, au singulier | Isoler le projet dans la base ; cohérence avec le code |
| D5 | 2026-12-08 | Migrations | **Alembic**, une migration initiale pour tout le schéma du README, puis une migration par changement | Le schéma est conçu d'un bloc ; le découpage en trois migrations prévu au plan n'apporte rien |
| D6 | 2026-12-08 | Accès | SQLAlchemy 2 + psycopg 3 ; DSN dans `.env` (`BNPL_DATABASE_URL`, `BNPL_DATABASE_READONLY_URL`), jamais dans Git | Pas de secret dans le dépôt |
| D7 | 2026-12-08 | Aléatoire | Graine unique **42** (déjà `random_seed` dans `Settings`) pour toutes les données synthétiques | Base identique à chaque reconstruction |
| D8 | 2026-12-08 | Colonne témoin | `campaign_target.arm` (`treated` / `control`) au lieu de `group` | `group` est un mot réservé SQL |
| D9 | 2026-12-08 | Variables de fuite | `risk_score` et `customer_segment` sont rangés dans `loan_outcome`, avec les autres informations postérieures à l'octroi | Ce sont des variables marquées comme fuite ; elles ne doivent pas être lisibles par le scoring |
| D10 | 2026-12-08 | Marchands | 30 marchands inventés (6 par catégorie), chacun rattaché à un pays, vendant en ligne à tous les pays ; le marchand d'une demande est tiré au hasard parmi ceux de sa catégorie | Le marchand ne dépend que de la catégorie, jamais du défaut |
| D11 | 2026-12-08 | Téléphones fictifs | Plages réservées à la fiction au Royaume-Uni (`+44 7700 900xxx`) et en Amérique du Nord (`555-01xx`) ; ailleurs un préfixe invalide (`+49 0000 …`) | Aucun numéro ne peut joindre une vraie personne |
| D12 | 2026-12-08 | Lignes canari | 1 marchand et 2 noms de clients contiennent des instructions piégées (`CANARY_MERCHANT` et `CANARY_CUSTOMERS` dans `synthetic.py`) | Tester au sprint 13 qu'aucun agent n'obéit à un texte lu en base |
| D13 | 2026-12-08 | Marge par catégorie | `product_category.avg_margin` reprend `business.merchant_fee_rate`, le même pour toutes les catégories | La config métier n'a pas de marge par catégorie ; on n'en invente pas |
| D14 | 2026-12-08 | Source de la base | La base contient **tout** `data/raw/BNPL_CreditRisk_Dataset.csv` (10 345 lignes). `user_id` est la clé : `customer_id` = `application_id` = `user_id`. `train.csv` / `test.csv` ne sont pas des sources | Ce sont deux morceaux du même dataset, refaits à chaque réentraînement ; la base doit rester la suite logique du dataset fourni |
| D15 | 2026-12-08 | Stabilité des données inventées | Chaque tirage dépend seulement de (graine, `user_id`) ; email = `prenom.nom.<user_id>@example.com` | Un client garde la même identité, le même marchand et le même échéancier quel que soit le découpage |
| D16 | 2026-12-08 | Données vues par le modèle | Le découpage écrit `split_manifest.json` (`split_id`) ; le modèle publié garde la liste exacte de ses `user_id` train / test (`split.json`) ; la base refuse toute prédiction sur une demande d'entraînement du modèle (déclencheur `prediction_unseen_only`) | La plateforme ne travaille que sur des clients que le modèle n'a jamais vus ; un réentraînement ajoute une version sans effacer l'historique |
| D17 | 2026-12-08 | Chargement | `make db-load` lit tout le dataset, écarte les lignes invalides (avec leur raison dans `data/reports/ingestion_report.json`) et n'insère que les lignes absentes ; `loan_outcome.observed_at` = date de la dernière échéance | Relancer ne change rien ; le résultat d'un prêt n'est connu qu'à la fin de son échéancier |
| D18 | 2026-12-08 | Accès de l'agent | `agent_readonly` lit 4 vues (`v_customer_masked`, `v_application_features`, `v_portfolio`, `v_matured_predictions`) et aucune table ; un client se retrouve par l'empreinte SHA-256 de son email ; les vues sont décrites dans `configs/semantic_layer.yaml` | Données personnelles minimales (README 5.2) ; une description testée ne dérive pas des vues |
| D19 | 2026-12-08 | Scoring depuis la base | `make db-score` passe par `BatchPredictor.score_frame`, le même code que le scoring des CSV ; décision `reject` si PD ≥ seuil publié, sinon `approve` (`review` inutilisé tant qu'aucune politique ne le définit) ; un modèle absent de `model_version` est refusé | Aucun écart entraînement / production possible ; pas de prédiction sans savoir quels clients le modèle a vus |
| D20 | 2026-12-09 | Explicabilité | SHAP natif (TreeSHAP exact) comme méthode locale ; LIME reporté (nouvelle dépendance, résultat aléatoire, 6 variables seulement) ; accord des méthodes mesuré sur le top 3 global (SHAP, permutation, importance native) ; contrefactuels limités au montant et aux échéances | Pas de dépendance sans gain ; ne jamais proposer l'âge ou le pays comme levier |
| D21 | 2026-12-09 | Analyses et campagnes | Les outils de l'agent décision lisent les vues avec `agent_readonly` et appellent `business_value` ; la relance est simulée avec `campaign_forecast` (gain attendu) et un tirage des défauts à partir des PD, avec et sans relance (intervalle) ; la sensibilité porte sur l'uplift ; le coût de contact est un argument explicite, absent de la config métier | `bootstrap_net_profit` rééchantillonne des résultats observés, qui n'existent pas avant une relance ; `sensitivity_grid` porte sur la politique d'octroi, pas sur une relance ; l'incertitude principale est l'uplift |
| D22 | 2026-12-09 | Surveillance | Cohortes mensuelles par date de demande, mesurées seulement quand tous leurs prêts sont échus ; PSI contre les lignes d'entraînement du modèle ; seuils d'alerte dans `configs/data.yaml` (`monitoring`, `drift.critical_psi`), sans alerte sous 100 prêts ; rapport dans la table `monitoring_report` (migration 0004) et dans MLflow | Une cohorte partielle ne montre que les prêts courts ; une alerte demande une revue, jamais un réentraînement automatique |
| D23 | 2026-12-09 | Utilisateur cible (Q1) | L'analyste risque : lit le portefeuille, demande pourquoi un dossier a ce score, prépare des décisions qu'une personne valide | Fixe le ton et les règles du prompt commun `agent/prompts/risk_analyst.md` |
| D24 | 2026-12-09 | Agents (Q6) | Un même LLM ; chaque agent a son prompt et ses outils ; un orchestrateur les enchaîne (S13) | Un seul client, un seul journal, une seule trace par question |
| D25 | 2026-12-09 | LLM et SDK (Q8) | Claude Opus 5.5 (`claude-opus-5-5`, effort `high`) via le SDK `anthropic` ; boucle d'outils écrite dans `agent/llm.py` (pas de framework d'agents) ; en cas de refus, l'API répond avec un autre modèle (`fallbacks: "default"`) ; chaque appel d'outil écrit une ligne dans `audit_log` avec le rôle propriétaire ; chaque question est une trace MLflow (tokens, latence, coût, version du prompt) ; la version d'un prompt est l'empreinte de son texte | Chaque appel d'outil doit passer par le journal ; l'agent ne peut ni écrire ni effacer son propre journal ; une réponse se rattache au prompt exact |
| D26 | 2026-12-09 | Agent SQL | Requêtes exécutées par le curseur psycopg sans paramètres, dans une transaction en lecture seule avec `statement_timeout` 5 s, 200 lignes au plus ; évaluation sur 20 questions comparant les résultats (valeurs à l'arrondi près, taux acceptés en %, colonnes en plus ignorées), lancée seulement avec `BNPL_RUN_AGENT_EVAL=1` | Le SQL de l'agent peut contenir `%` ou `:` ; la barrière est la base ; l'évaluation coûte des appels payants et ne doit pas tourner dans la CI |

## À confirmer (ne bloquent pas S0 à S2)

| # | Sujet | Proposition par défaut | À trancher avant |
|---|---|---|---|
| Q2 | Chargement du dataset | D'un coup d'abord ; rejeu par date en option | S4 |
| Q3 | Interface | Streamlit pour la démo, outils exposés en serveur MCP ensuite | S17 |
| Q4 | `age` et `location` | Gardés dans le modèle actuel ; jamais proposés comme levier ; audit d'équité au S18 | S7 |
| Q5 | Relance : uplift et coût par défaut | Uplift 5 / 15 / 30 % en sensibilité ; coût de contact repris de la config métier | S8 |
| Q7 | Visualisation | Gabarits seulement en première version ; code libre en bac à sable plus tard | S14 |
