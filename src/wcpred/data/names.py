"""Team-name normalisation.

The free results dataset (martj42) uses common English spellings such as
"United States", "South Korea", and "Ivory Coast". FIFA and most news sources
use "USA", "Korea Republic", "Cote d'Ivoire", etc. This module maps the latter
onto the dataset spelling, and additionally resolves names fuzzily (case- and
diacritic-insensitive) so a config typed without accents still matches the data.
"""
from __future__ import annotations

import unicodedata

# Explicit aliases: source spelling -> dataset (martj42) spelling.
ALIASES: dict[str, str] = {
    "usa": "United States",
    "united states of america": "United States",
    "korea republic": "South Korea",
    "republic of korea": "South Korea",
    "korea dpr": "North Korea",
    "ir iran": "Iran",
    "iran islamic republic of": "Iran",
    "cote divoire": "Ivory Coast",
    "cabo verde": "Cape Verde",
    "turkiye": "Turkey",
    "czechia": "Czech Republic",
    "china pr": "China",
    "chinese taipei": "Taiwan",
    "the gambia": "Gambia",
    "kyrgyz republic": "Kyrgyzstan",
    "st kitts and nevis": "Saint Kitts and Nevis",
    "st lucia": "Saint Lucia",
    "st vincent and the grenadines": "Saint Vincent and the Grenadines",
}


def _fold(name: str) -> str:
    """Lowercase, strip diacritics and punctuation for fuzzy matching."""
    decomposed = unicodedata.normalize("NFKD", name)
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = "".join(c if c.isalnum() or c.isspace() else " " for c in no_accents)
    return " ".join(cleaned.lower().split())


def normalize_team(name: str) -> str:
    """Map a single team name onto the dataset spelling via the alias table.

    Names not in the alias table are returned trimmed but otherwise unchanged.
    Non-string input (None, NaN from an empty fixture slot) is returned as is.
    """
    if not isinstance(name, str):
        return name
    stripped = name.strip()
    return ALIASES.get(_fold(stripped), stripped)


def resolve_against_known(name: str, known: set[str]) -> str | None:
    """Resolve ``name`` to a member of ``known`` (teams seen in the data).

    Resolution order: exact -> alias -> diacritic/case-insensitive fold.
    Returns None if no match is found, so callers can raise a clear error or
    flag the team as cold-start.
    """
    if not isinstance(name, str):
        return None
    if name in known:
        return name
    aliased = normalize_team(name)
    if aliased in known:
        return aliased
    folded = {_fold(k): k for k in known}
    return folded.get(_fold(name))
