"""French-aware answer normalisation, token F1 and abstention detection."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

ABSTAIN = "INCONNU"

_ARTICLES = re.compile(r"\b(le|la|les|l|un|une|des|du|de|d|au|aux|a|an|the)\b")
_PUNCT = set(string.punctuation) | {"«", "»", "’", "–", "—", "…"}


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize(text: str) -> str:
    """Lower-case, drop accents, punctuation, articles and extra spaces."""
    text = strip_accents(text.lower())
    text = "".join(" " if c in _PUNCT else c for c in text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 between two strings after normalisation."""
    p, r = normalize(prediction).split(), normalize(reference).split()
    if not p or not r:
        return float(p == r)
    same = sum((Counter(p) & Counter(r)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def best_f1(prediction: str, references: list[str] | tuple[str, ...]) -> float:
    return max((f1(prediction, r) for r in references), default=0.0)


def same_answer(a: str, b: str, threshold: float = 0.5) -> bool:
    """Two model answers agree when they normalise to the same text or overlap (F1 >= threshold)."""
    if is_abstention(a) or is_abstention(b):
        return is_abstention(a) and is_abstention(b)
    return normalize(a) == normalize(b) or f1(a, b) >= threshold


# free-text refusals seen in the outputs of the "lenient" prompt (no INCONNU instruction)
_REFUSALS = (
    "NE PERMET PAS",
    "PAS DE REPONSE",
    "AUCUNE REPONSE",
    "PAS D'INFORMATION",
    "AUCUNE INFORMATION",
    "PAS DE DONNEES",
    "PAS MENTIONNE",
    "NON MENTIONNE",
    "NE MENTIONNE PAS",
    "NON SPECIFIE",
    "PAS SPECIFIE",
    "N'INCLUT PAS DE MENTION",
    "AUCUN PASSAGE",
    "AUCUNE MENTION",
    "PAS DE PASSAGE",
    "IL N'Y A AUCUN",
    "IL N'Y A PAS DE REPONSE",
    "N'Y A PAS D'INFORMATION",
    "JE NE PEUX PAS",
    "JE N'AI PAS TROUVE",
    "DESOLE",
    "N'EST PAS PERTINENT",
)


def is_abstention(answer: str) -> bool:
    """INCONNU, an empty answer, or a free-text refusal ("Pas de réponse dans les passages")."""
    a = strip_accents(answer.strip().upper()).replace("’", "'")
    return (
        a.startswith(ABSTAIN)
        or a in {"", "UNKNOWN", "JE NE SAIS PAS", "AUCUN", "AUCUNE", "N/A"}
        or a.startswith("JE N'AI PAS ACCES")
        or any(r in a for r in _REFUSALS)
    )


def clean(text: str) -> str:
    """First line of a generation, without a 'Réponse :' prefix, quotes or final full stop."""
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(réponse|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip().rstrip(".").strip("\"'«» ").rstrip(".").strip()
