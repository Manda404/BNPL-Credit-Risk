"""Sign-in of the chat app (sprint S17)."""

from __future__ import annotations

import pytest

from bnpl_credit_risk.agent.auth import add_user, hash_password, password_matches, sign_in

PASSWORD = "correct horse battery"


def test_a_password_is_stored_salted_and_checked() -> None:
    stored = hash_password(PASSWORD)
    assert PASSWORD not in stored and stored != hash_password(PASSWORD)  # random salt
    assert password_matches(PASSWORD, stored)
    assert not password_matches(PASSWORD + "!", stored)


def test_sign_in_returns_the_name_only_with_the_right_password(tmp_path) -> None:
    users = tmp_path / "users"
    assert sign_in(users, "alice", PASSWORD) is None  # no file yet
    add_user(users, "alice", PASSWORD)

    assert sign_in(users, " alice ", PASSWORD) == "alice"
    assert sign_in(users, "alice", "wrong password!") is None
    assert sign_in(users, "bob", PASSWORD) is None
    assert oct(users.stat().st_mode & 0o777) == "0o600"


@pytest.mark.parametrize(
    "name, password, message",
    [
        ("decision_agent", PASSWORD, "person"),
        ("a:b", PASSWORD, "person"),
        ("", PASSWORD, "person"),
        ("carol", "short", "12 characters"),
    ],
)
def test_add_user_refuses(tmp_path, name, password, message) -> None:
    with pytest.raises(ValueError, match=message):
        add_user(tmp_path / "users", name, password)


def test_a_user_is_added_once(tmp_path) -> None:
    add_user(tmp_path / "users", "alice", PASSWORD)
    with pytest.raises(ValueError, match="already exists"):
        add_user(tmp_path / "users", "alice", PASSWORD)
