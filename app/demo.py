"""Recorded demo of the README's three scenarios (sprint S17), through the app itself.

Drives app/streamlit_app.py headless (Streamlit's AppTest), signed in as a demo user,
with the real database and the Claude API, and writes what the screen shows to
docs/agent/demo_s17.md. Run: `poetry run python app/demo.py` (costs a few cents).
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

from bnpl_credit_risk.agent.auth import add_user
from bnpl_credit_risk.settings import project_root

SCENARIOS = (
    "Donne-moi les informations du client amelia.walker.00102@example.com.",
    "Est-ce que la demande 106 est à risque, avec quelle probabilité, et pourquoi ?",
    "Analyse les clients 120 à 340 et dis-moi ce qu'on gagne à les relancer, "
    "à 2 $ par contact, avec l'uplift estimé par le modèle.",
)
USER, PASSWORD = "demo", "demo-password-s17"


def main() -> int:
    users = Path(tempfile.mkdtemp()) / "users"
    add_user(users, USER, PASSWORD)
    os.environ["BNPL_APP_USERS_FILE"] = str(users)  # read by the app's settings

    app = AppTest.from_file(str(project_root() / "app" / "streamlit_app.py"), default_timeout=600)
    app.run()
    app.text_input[0].input(USER)
    app.text_input[1].input(PASSWORD)
    app.button[0].click().run()
    assert app.session_state["user"] == USER, "sign-in failed"

    lines = [
        "# Démo S17 : les trois scénarios du README dans l'interface",
        "",
        f"Enregistrée le {date.today():%Y-%m-%d} par `app/demo.py` : l'application Streamlit "
        f"pilotée sans navigateur, connectée en tant que `{USER}`, base réelle, Claude Haiku. "
        "Ce qui suit est ce que l'écran affiche, dans l'ordre.",
    ]
    failed = 0
    for number, question in enumerate(SCENARIOS, 1):
        app.chat_input[0].set_value(question).run()
        turn = app.session_state["turns"][-1]
        lines += ["", f"## Scénario {number}", "", f"**Question** : {question}", ""]
        if turn.error or app.exception:
            failed += 1
            lines += [f"**Erreur** : {turn.error or app.exception}"]
            continue
        lines += ["**Réponse**", "", turn.text, ""]
        lines += [
            "**Contrôle des chiffres** : "
            + (
                "chiffres sans source : " + ", ".join(turn.unsupported)
                if turn.unsupported
                else "chaque chiffre vient d'un résultat d'outil."
            ),
            "",
            "**Détails affichés** (appels d'outils, sources, requêtes)",
            "",
        ]
        for step in turn.steps:
            where = f"source `{step.source}`" if step.source else "erreur"
            version = f", modèle {step.model_version}" if step.model_version else ""
            lines.append(f"- `{step.agent}` · `{step.tool}` : {where}{version}")
            if step.sql:
                lines += ["", "  ```sql", *(f"  {row}" for row in step.sql.splitlines()), "  ```"]
            if step.chart:
                lines.append(f"  - graphique : `{Path(step.chart).name}`")
        if turn.cost is not None:
            lines += ["", f"Coût : {turn.cost:.4f} $"]

    out = project_root() / "docs" / "agent" / "demo_s17.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(SCENARIOS) - failed}/{len(SCENARIOS)} scenarios answered, written to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
