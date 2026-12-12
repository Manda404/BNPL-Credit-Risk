# Démo S17 : les trois scénarios du README dans l'interface

Enregistrée le 2026-12-11 par `app/demo.py` : l'application Streamlit pilotée sans navigateur, connectée en tant que `demo`, base réelle, Claude Haiku. Ce qui suit est ce que l'écran affiche, dans l'ordre.

## Scénario 1

**Question** : Donne-moi les informations du client amelia.walker.00102@example.com.

**Réponse**

**Client 102** (e-mail retrouvé par hachage ; l'adresse complète n'est pas affichée dans les vues)

**Client** (source : `v_customer_masked`)
- Pays : UK, ville : London
- Inscrit le 2023-02-11, canal préféré : e-mail
- Aucun contact enregistré (`last_contacted_at` vide, source : `v_portfolio`)

**Demande et prêt** (source : `v_portfolio` et `v_application_features`, un seul dossier, identifiant 102)
- Date de la demande : 2024-11-27
- Montant : 5 000,0, en 12 mensualités
- Catégorie : Fashion, marchand : Draperion, pays : UK
- Défaut observé : non
- Retard de remboursement : 14 jours, 2 paiements manqués
- Date d'issue observée : 2025-11-27

**Profil du demandeur** (source : `v_application_features`)
- Âge : 43 ans, statut : Student
- Revenu mensuel : 24 058,9
- Score de crédit : 344
- Ratio dette/revenu : 0,208

**Score du modèle** (source : `v_portfolio` et `v_matured_predictions`)
- Version : 2026-12-08_222133
- PD prédite : 0,555
- Seuil de décision : 0,276
- Décision : **reject** (rejet)
- Issue observée pour cette prédiction : pas de défaut

**Points à vérifier avant toute lecture**
- La décision est « reject », alors que le dossier a une issue de remboursement observée (retards, paiements manqués). Un dossier rejeté ne devrait pas avoir de prêt suivi. Il faut confirmer si le prêt a bien été accordé.
- Le score a été calculé le 2026-12-08, après la date de demande et après la date d'issue. Cela peut venir d'un recalcul rétroactif ; à confirmer.
- Les vues n'ont ni statut du prêt, ni échéancier, ni table de prêts. Le prêt est déduit de la demande.

**Décision à prendre :** la personne qui valide doit confirmer le statut réel du prêt et la décision de rejet. Je ne peux pas modifier de données ni agir sur ce dossier. Si vous voulez examiner les raisons du score (PD 0,555 contre seuil 0,276), je peux demander une explication au modèle.

**Contrôle des chiffres** : chaque chiffre vient d'un résultat d'outil.

**Détails affichés** (appels d'outils, sources, requêtes)

- `sql_agent` · `run_select` : source `agent_readonly`

  ```sql
  SELECT cm.customer_id, cm.email_masked, cm.country, cm.city, cm.signup_date, cm.preferred_channel
  FROM v_customer_masked cm
  WHERE cm.email_sha256 = encode(sha256(convert_to(lower('amelia.walker.00102@example.com'), 'UTF8')), 'hex')
  ```
- `sql_agent` · `run_select` : source `agent_readonly`

  ```sql
  SELECT p.application_id, p.purchase_amount, p.bnpl_installments, p.transaction_date, p.default_flag, p.repayment_delay_days, p.missed_payments, p.observed_at, p.country, p.category, p.merchant, p.pd, p.decision, p.threshold, p.model_version, p.scored_at, p.last_contacted_at
  FROM v_portfolio p
  WHERE p.customer_id = 102
  ORDER BY p.transaction_date
  ```
- `sql_agent` · `run_select` : source `agent_readonly`

  ```sql
  SELECT f.application_id, f.age, f.employment_type, f.monthly_income, f.credit_score, f.purchase_amount, f.product_category, f.bnpl_installments, f.app_usage_frequency, f.location, f.transaction_date, f.debt_to_income_ratio
  FROM v_application_features f
  WHERE f.customer_id = 102
  ORDER BY f.transaction_date
  ```
- `sql_agent` · `run_select` : source `agent_readonly`

  ```sql
  SELECT m.prediction_id, m.application_id, m.model_version, m.pd, m.decision, m.threshold, m.scored_at, m.default_flag, m.observed_at
  FROM v_matured_predictions m
  JOIN v_portfolio p USING (application_id)
  WHERE p.customer_id = 102
  ORDER BY m.scored_at
  ```

Coût : 0.0015 $

## Scénario 2

**Question** : Est-ce que la demande 106 est à risque, avec quelle probabilité, et pourquoi ?

**Réponse**

**Demande 106 : risque élevé, la PD est de 0,5874 (environ 59 %).** Le modèle recommande un rejet.

**Probabilité et décision** (source : explain_application, modèle 2026-12-08_222133, approuvé)
- PD : **0,5874**
- Seuil de décision : **0,2759**. La PD est au-dessus du seuil, donc le modèle recommande **rejet**.

**Pourquoi** (contributions SHAP en log-odds, source : explain_application)
1. `credit_score` = 541 : **+0,7243** (hausse du risque)
2. `monthly_income` = 72 644,94 : **+0,1823** (hausse du risque)
3. `purchase_amount` = 5 000,00 : **+0,0371** (hausse du risque)
4. `age` = 25 : **+0,0359** (hausse du risque)
5. `employment_type` = Salaried : **−0,0046** (baisse du risque)

La méthode par occlusion (remplacement de chaque variable par sa valeur typique du portefeuille) désigne aussi `credit_score` en premier (−0,2095 quand il est neutralisé). Les deux méthodes concordent. Pour `monthly_income`, l'occlusion donne +0,1895 ; `debt_to_income_ratio` donne +0,0709, sans apparaître dans le top 5 SHAP.

**Contrefactuel**
- Seul `purchase_amount` a été testé : le statut est **non atteignable**, la PD ne passe pas sous le seuil par ce levier seul. L'outil ne précise pas la plage testée. `installments` n'a pas été testé.

**Hypothèses et limites** (fournies par l'outil)
- Les contributions décrivent la contribution au score du modèle, pas des causes de défaut.
- L'occlusion remplace chaque variable par sa valeur typique du portefeuille.
- Données : `v_application_features` jointe à `v_portfolio`, en lecture seule.

**À décider par une personne :** accepter le rejet recommandé ou passer la demande en revue manuelle. Je n'ai pas chiffré les conséquences économiques de cette décision ; je peux le faire si vous le demandez.

**Contrôle des chiffres** : chaque chiffre vient d'un résultat d'outil.

**Détails affichés** (appels d'outils, sources, requêtes)

- `explain_agent` · `explain_application` : source `v_application_features JOIN v_portfolio (agent_readonly), approved model`, modèle 2026-12-08_222133

Coût : 0.0012 $

## Scénario 3

**Question** : Analyse les clients 120 à 340 et dis-moi ce qu'on gagne à les relancer, à 2 $ par contact, avec l'uplift estimé par le modèle.

**Réponse**

**Réponse courte :** pour les demandes 120 à 340, le gain espéré d'une relance des prêts accordés est d'environ **298 $**, avec un coût de contacts de **10 $**. Ce gain est très incertain : dans la plupart des tirages, la campagne perd seulement le coût des contacts.

**Chiffres (source : outil `simulate_campaign`, modèle 2026-12-08_222133)**
- Cibles : 5 prêts accordés, tous contactés. Groupe témoin : 0.
- Gain espéré : 297,95 $.
- Intervalle 5 %–95 % : de -10,00 $ à 3 656,67 $.
- Probabilité de perte : 92,15 %.
- Sensibilité à l'uplift (gain espéré) : 0,05 → 58,70 $ ; 0,15 → 196,10 $ ; 0,225 (uplift moyen estimé par le modèle) → 299,19 $ ; 0,30 → 402,20 $.

**Points à vérifier**
- L'outil ne dit pas explicitement si le gain de 297,95 $ est net du coût de contact. L'agent le déduit du plancher de -10 $, sans le recalculer. Demandez la confirmation avant de le présenter comme un gain net.
- Le seuil de PD n'est pas renvoyé par l'outil. Je ne peux pas le donner.

**Hypothèses (outil `simulate_campaign`)**
- L'uplift vient d'un modèle T-learner (notebook 10), ajusté sur une relance **simulée**, car les données n'en contiennent aucune. C'est une illustration, pas une mesure.
- Coût par contact : 2 $ ; part témoin prévue : 10 % ; LGD : 75 % ; commission marchand : 4 % ; TAEA client : 20 % ; coût de financement : 6 % ; coût opérationnel : 5 $ par prêt.
- Simulation : 2 000 tirages, graine 42. L'intervalle ne couvre que le hasard des défauts, pas l'incertitude sur l'uplift.
- Les demandes refusées sont hors périmètre.

**À décider**
- Avec 5 cibles et aucun témoin, la campagne ne mesurera pas son effet. Un test chiffré demanderait davantage de prêts et un groupe témoin.
- Je peux chiffrer une autre plage ou les N prêts à plus fort uplift. Je ne prépare un brouillon de campagne que sur demande explicite, et toute validation reste à une personne.

**Contrôle des chiffres** : chaque chiffre vient d'un résultat d'outil.

**Détails affichés** (appels d'outils, sources, requêtes)

- `decision_agent` · `simulate_campaign` : source `v_portfolio JOIN v_application_features (agent_readonly)`, modèle 2026-12-08_222133

Coût : 0.0017 $
