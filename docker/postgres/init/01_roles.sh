#!/usr/bin/env bash
# Creates the agent's read-only login role. Runs once, on an empty data volume
# (docker-entrypoint-initdb.d), and can be run by hand against any server:
#   PGHOST=... PGUSER=bnpl_owner PGDATABASE=bnpl BNPL_DB_AGENT_PASSWORD=... bash 01_roles.sh
# The role gets no privilege here: migration 0003 grants it read access to the views.
set -euo pipefail
: "${BNPL_DB_AGENT_PASSWORD:?BNPL_DB_AGENT_PASSWORD is required}"
# Inside the container, connect as the image's POSTGRES_USER / POSTGRES_DB.
export PGUSER="${PGUSER:-${POSTGRES_USER:-bnpl_owner}}"
export PGDATABASE="${PGDATABASE:-${POSTGRES_DB:-bnpl}}"

psql -v ON_ERROR_STOP=1 -v agent_password="$BNPL_DB_AGENT_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE agent_readonly LOGIN PASSWORD %L', :'agent_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_readonly')\gexec
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SQL
