.PHONY: install lint format format-check typecheck test ci predict-batch clean serve-api test-api \
	db-up db-down db-reset db-migrate db-load db-score db-explain db-monitor db-psql db-diagram \
	campaign-list campaign-approve campaign-cancel campaign-measure app app-user model-card

install:
	poetry install

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

format-check:
	poetry run ruff format --check .

typecheck:
	poetry run python -m mypy src

test:
	poetry run python -m pytest

# Same checks as .github/workflows/ci.yml, to run before pushing.
ci: lint format-check typecheck test

predict-batch:
	poetry run bnpl-risk predict-batch --input data/processed/applications_to_score.csv --output data/predictions/predictions.csv

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage

# FastAPI : la clé BNPL_API_API_KEY doit être configurée avant le démarrage.
serve-api:
	poetry run bnpl-api

test-api:
	poetry run python -m pytest tests/integration/test_realtime_api.py --no-cov

# Base opérationnelle (docker-compose.db.yml). Copier .env.example en .env d'abord.
DB_COMPOSE = docker compose --env-file .env -f docker-compose.db.yml

db-up:
	$(DB_COMPOSE) up -d --wait

db-down:
	$(DB_COMPOSE) down

# Supprime le volume : la base repart de zéro (rôles recréés, schéma à migrer).
db-reset:
	$(DB_COMPOSE) down -v
	$(DB_COMPOSE) up -d --wait
	$(MAKE) db-migrate

db-migrate:
	poetry run alembic upgrade head

db-load:
	poetry run python -m bnpl_credit_risk.data_platform.ingestion

db-score:
	poetry run python -m bnpl_credit_risk.data_platform.scoring

db-explain:
	poetry run python -m bnpl_credit_risk.data_platform.explanations

db-monitor:
	poetry run python -m bnpl_credit_risk.data_platform.monitoring

# Campagnes : la validation est humaine (BY = votre nom), aucun agent ne peut la faire.
campaign-list:
	poetry run python -m bnpl_credit_risk.data_platform.campaigns list

campaign-approve:
	poetry run python -m bnpl_credit_risk.data_platform.campaigns approve $(ID) --by "$(BY)"

campaign-cancel:
	poetry run python -m bnpl_credit_risk.data_platform.campaigns cancel $(ID)

campaign-measure:
	poetry run python -m bnpl_credit_risk.data_platform.campaigns measure $(ID)

# Interface de chat (S17) : http://localhost:8501 ; un utilisateur par make app-user NAME=<nom>.
app:
	poetry run streamlit run app/streamlit_app.py --server.address 127.0.0.1

app-user:
	poetry run python -m bnpl_credit_risk.agent.auth "$(NAME)"

# Model card + audit d'équité du modèle publié (S18) : à relancer à chaque nouveau modèle.
model-card:
	poetry run python -m bnpl_credit_risk.evaluation.model_card

db-psql:
	$(DB_COMPOSE) exec postgres psql -U bnpl_owner -d bnpl

# Régénère docs/agent/images/schema_base_de_donnees.png depuis les modèles SQLAlchemy.
db-diagram:
	poetry run python -m bnpl_credit_risk.data_platform.diagram
