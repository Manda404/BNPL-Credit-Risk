"""Simple sign-in for the chat app (sprint S17): who asks is who `audit_log` names.

Users live in `settings.app_users_file` (git-ignored), one `name:hash` line each,
the hash being PBKDF2-SHA256 with a random salt. `make app-user NAME=<name>` asks
for the password and adds the line; nobody's password is stored in clear.

shortcut: a local file of users, no roles, no lockout after failed attempts; move
to the company's single sign-on (OIDC, `st.login`) before anyone outside the team
uses the app.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import os
from pathlib import Path

from bnpl_credit_risk.data_platform.campaigns import AGENT_NAMES
from bnpl_credit_risk.settings import get_settings

ITERATIONS = 600_000  # OWASP 2023 figure for PBKDF2-SHA256


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def password_matches(password: str, stored: str) -> bool:
    _, iterations, salt, digest = stored.split("$")
    computed = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), int(iterations)
    )
    return hmac.compare_digest(computed.hex(), digest)


def read_users(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    lines = (line.strip() for line in path.read_text().splitlines())
    return dict(line.split(":", 1) for line in lines if line and not line.startswith("#"))


def sign_in(path: Path, name: str, password: str) -> str | None:
    """The user's name if the password is theirs, else None."""
    stored = read_users(path).get(name.strip())
    return name.strip() if stored and password_matches(password, stored) else None


def add_user(path: Path, name: str, password: str) -> None:
    name = name.strip()
    if not name or ":" in name or name.lower() in AGENT_NAMES:
        raise ValueError(f"Not a person's name: {name!r}")
    if name in read_users(path):
        raise ValueError(f"{name} already exists in {path}")
    if len(password) < 12:
        raise ValueError("A password needs at least 12 characters")
    with path.open("a") as users:
        users.write(f"{name}:{hash_password(password)}\n")
    path.chmod(0o600)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a user to the chat app.")
    parser.add_argument("name")
    name = parser.parse_args().name
    password = getpass.getpass(f"Password for {name}: ")
    if password != getpass.getpass("Again: "):
        raise SystemExit("The two passwords differ")
    settings = get_settings()
    path = settings.resolve(settings.app_users_file)
    add_user(path, name, password)
    print(f"{name} added to {path}")


if __name__ == "__main__":
    main()
