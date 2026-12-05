"""Per-step transcripts, with secrets redacted before anything is written."""

from __future__ import annotations

import os
import re
from pathlib import Path

SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET)$")
MIN_SECRET_LEN = 4  # shorter values would redact ordinary words


def secret_values(*envs: dict[str, str]) -> dict[str, str]:
    """name -> value for LAMBDA_API_KEY and every variable whose name ends KEY, TOKEN or SECRET."""
    found: dict[str, str] = {}
    for env in envs or (dict(os.environ),):
        for name, value in env.items():
            if (name == "LAMBDA_API_KEY" or SECRET_NAME.search(name.upper())) and len(str(value)) >= MIN_SECRET_LEN:
                found[name] = str(value)
    return found


class Redactor:
    def __init__(self, secrets: dict[str, str]):
        # Longest first, so a secret containing another is replaced whole.
        self._pairs = sorted(secrets.items(), key=lambda kv: -len(kv[1]))

    def __call__(self, text: str) -> str:
        for name, value in self._pairs:
            text = text.replace(value, f"[REDACTED {name}]")
        return text


def write(path: Path, redact: Redactor, *, command: str, started: str, ended: str,
          exit_code: int | None, output: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (
        f"command: {command}\nstarted: {started}\nended:   {ended}\n"
        f"exit:    {'none' if exit_code is None else exit_code}\n"
        + (f"note:    {note}\n" if note else "")
        + "--- output ---\n" + output
    )
    path.write_text(redact(body))
