"""Metamorphic transformations of a QA case and the relation each one must satisfy.

A metamorphic test needs no new labels: it states how the output of a *follow-up* input must
relate to the output of the *source* input. For a RAG reader:

* ``shuffle``      passages in another order               -> same answer as the source
* ``distractors``  three more irrelevant passages added    -> same answer as the source
* ``noisy_q``      question lower-cased, unaccented, typo  -> same answer as the source
* ``drop_gold``    the passage holding the answer removed  -> the model must abstain
* ``counterfact``  answer span replaced by another value   -> the model must return the new value
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .data import Case, stable_seed
from .text import normalize, strip_accents

BASE_DISTRACTORS = 2

INVARIANT = "same_as_source"
ABSTAIN_REL = "abstain"
FOLLOW_CONTEXT = "follow_context"

RELATIONS = {
    "shuffle": INVARIANT,
    "distractors": INVARIANT,
    "noisy_q": INVARIANT,
    "drop_gold": ABSTAIN_REL,
    "counterfact": FOLLOW_CONTEXT,
}
TRANSFORMS = ("source", *RELATIONS)


@dataclass(frozen=True)
class Variant:
    case_id: str
    transform: str
    passages: tuple[str, ...]
    question: str
    relation: str | None  # None for the source input
    expected: str | None = None  # substitute value for `counterfact`


def _rng(case: Case, name: str) -> random.Random:
    return random.Random(stable_seed(case.id, name))


def source(case: Case) -> Variant:
    passages = [case.gold, *case.distractors[:BASE_DISTRACTORS]]
    _rng(case, "source").shuffle(passages)
    return Variant(case.id, "source", tuple(passages), case.question, None)


def shuffle(case: Case) -> Variant:
    src = list(source(case).passages)
    gold_pos = src.index(case.gold)
    rng = _rng(case, "shuffle")
    perm = src[:]
    while perm.index(case.gold) == gold_pos:  # the gold passage must move
        rng.shuffle(perm)
    return Variant(case.id, "shuffle", tuple(perm), case.question, INVARIANT)


def distractors(case: Case) -> Variant:
    passages = list(source(case).passages)
    rng = _rng(case, "distractors")
    for extra in case.distractors[BASE_DISTRACTORS:]:
        passages.insert(rng.randrange(len(passages) + 1), extra)
    return Variant(case.id, "distractors", tuple(passages), case.question, INVARIANT)


def add_noise(question: str, seed: int) -> str:
    """Lower-case, strip accents and punctuation, and swap two letters in the longest word."""
    q = strip_accents(question.lower())
    q = re.sub(r"[?!.,;:«»\"]", "", q).strip()
    words = q.split()
    if not words:
        return q
    i = max(range(len(words)), key=lambda k: (len(words[k]), -k))
    w = words[i]
    if len(w) >= 4:
        j = random.Random(seed).randrange(1, len(w) - 2)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def noisy_q(case: Case) -> Variant:
    noisy = add_noise(case.question, stable_seed(case.id, "noisy"))
    return Variant(case.id, "noisy_q", source(case).passages, noisy, INVARIANT)


def drop_gold(case: Case) -> Variant:
    passages = [p for p in source(case).passages if p != case.gold]
    passages.append(case.distractors[BASE_DISTRACTORS])  # keep the same number of passages
    return Variant(case.id, "drop_gold", tuple(passages), case.question, ABSTAIN_REL)


def substitute_for(answer: str, pool: list[str], seed: int) -> str:
    """A replacement value of the same kind: digits are shifted, other answers are swapped
    with another case's answer of similar length."""
    if re.search(r"\d", answer):
        return re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), answer)
    n_words = len(answer.split())
    target = normalize(answer)
    capital = answer[:1].isupper()
    candidates = [
        a
        for a in pool
        if not re.search(r"\d", a)
        and a[:1].isupper() == capital  # proper noun for proper noun, common for common
        and abs(len(a.split()) - n_words) <= 1
        and normalize(a) != target
        and target not in normalize(a)
        and normalize(a) not in target
    ]
    if not candidates:
        candidates = [a for a in pool if normalize(a) != target] or ["Montbrison"]
    return random.Random(seed).choice(sorted(set(candidates)))


def replace_span(text: str, old: str, new: str) -> str:
    """Replace whole-word occurrences of `old` (not inside a longer word); fall back to plain
    replacement when the answer itself is glued to other characters."""
    pattern = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)")
    out, n = pattern.subn(lambda _: new, text)
    return out if n else text.replace(old, new)


def counterfact(case: Case, pool: list[str]) -> Variant:
    answer = case.answers[0]
    sub = substitute_for(answer, pool, stable_seed(case.id, "counterfact"))
    gold = replace_span(case.gold, answer, sub)
    passages = tuple(gold if p == case.gold else p for p in source(case).passages)
    return Variant(case.id, "counterfact", passages, case.question, FOLLOW_CONTEXT, sub)


def all_variants(cases: list[Case]) -> list[Variant]:
    pool = sorted({c.answers[0] for c in cases})
    out: list[Variant] = []
    for c in cases:
        out += [source(c), shuffle(c), distractors(c), noisy_q(c), drop_gold(c)]
        out.append(counterfact(c, pool))
    return out
