"""System prompts of the agents, versioned in the repository (agent/prompts/*.md).

A prompt's version is the hash of its text: it changes with any edit, and every
trace records it, so an answer can be traced back to the exact prompt.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str

    @property
    def version(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]


def load_prompt(name: str) -> Prompt:
    return Prompt(name, (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8"))
