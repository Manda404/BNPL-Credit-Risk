"""Check that every figure of an answer comes from a tool (sprint S12).

An agent must not round, convert or compute a figure on its own: each number in
its answer has to match a number returned by a tool, at the precision the answer
shows. A rate may be shown as a percentage or a fraction (0.41 <-> 41 %). Numbers of the question
are allowed: the agent may repeat them.

shortcut: the parser reads 1,234 / 1 234 as thousands and 41,0 / 1 234,5 as
decimals; an answer mixing other conventions can be flagged wrongly. Upgrade to a
per-language parser if a reviewer finds false alarms.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

SPACES = "   "  # no-break, narrow no-break and plain space
GROUPED = rf"\d{{1,3}}(?:([,{SPACES}])\d{{3}}(?!\d))+(?:[.,]\d+)?"
# Not after a letter, digit or dot (inside a word or a version); after `_` it
# counts, as in the key gain_95%.
# A number joined to a word by a hyphen is part of a name (SHA-256, ISO-8601), not a figure.
NUMBER = re.compile(
    rf"(?<![A-Za-z0-9.])(?<![A-Za-z]-)(?:{GROUPED}|\d+(?:[.,]\d+)?(?:e-?\d+)?)", re.IGNORECASE
)
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
CODE = re.compile(r"```.*?```|`[^`]*`", re.DOTALL)


def numbers(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals shown) of every number in `text`."""
    found = []
    for match in NUMBER.finditer(text):
        written = match.group()
        if match.group(1) == "," and not written.startswith("0,"):
            plain = written.replace(",", "")  # 2,166 or 2,166.5 (no group starts with 0)
        else:
            plain = re.sub(f"[{SPACES}]", "", written).replace(",", ".")  # 10 345,06 or 41,0
        decimals = len(plain.split(".")[1].split("e")[0]) if "." in plain else 0
        found.append((written, float(plain), decimals))
    return found


def unsupported_figures(answer: str, tool_outputs: Iterable[str], question: str = "") -> list[str]:
    """Numbers of `answer` that no tool output (nor the question) gives."""
    known = [abs(value) for text in [*tool_outputs, question] for _, value, _ in numbers(text)]
    # List markers (1. 2. ...) and quoted code are not figures.
    prose = LIST_MARKER.sub(" ", CODE.sub(" ", answer))
    missing = []
    for match in NUMBER.finditer(prose):
        written, value, decimals = numbers(match.group())[0]
        # shortcut: small whole numbers (0-10, not a %) are taken as counts or ranks
        # ("7 merchants", "rank 3") and not checked; upgrade by matching them to list
        # lengths of the tool outputs if a wrong small figure slips through.
        if decimals == 0 and value <= 10 and not prose[match.end() :].lstrip().startswith("%"):
            continue
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(
            min(abs(value - c) for c in (candidate, 100 * candidate, candidate / 100)) <= tolerance
            for candidate in known
        ):
            missing.append(written)
    return missing
