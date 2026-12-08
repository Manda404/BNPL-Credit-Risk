from __future__ import annotations

import pytest

from bnpl_credit_risk.data_platform import diagram


def test_diagram_renders_every_table(tmp_path):
    output = diagram.render(tmp_path / "schema.png")

    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_diagram_refuses_a_table_without_position(tmp_path, monkeypatch):
    layout = dict(diagram.LAYOUT)
    layout.pop("audit_log")
    monkeypatch.setattr(diagram, "LAYOUT", layout)

    with pytest.raises(ValueError, match="audit_log"):
        diagram.render(tmp_path / "schema.png")
