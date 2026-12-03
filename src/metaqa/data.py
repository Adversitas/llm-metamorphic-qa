"""Build retrieval-style QA cases from PIAF: one gold paragraph plus distractor paragraphs.

PIAF (AgentPublic/piaf, Etalab) is a French SQuAD-style dataset: Wikipedia paragraphs, questions
written by volunteers and the answer span. A *case* simulates what a RAG reader receives after
retrieval: the gold paragraph mixed with paragraphs from other articles.
"""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    question: str
    answers: tuple[str, ...]
    gold: str
    distractors: tuple[str, ...]  # pool of paragraphs from other articles, in a fixed order
    meta: dict = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["answers"] = list(self.answers)
        d["distractors"] = list(self.distractors)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Case:
        return cls(
            d["id"],
            d["title"],
            d["question"],
            tuple(d["answers"]),
            d["gold"],
            tuple(d["distractors"]),
            d.get("meta", {}),
        )


def stable_seed(*parts: object) -> int:
    """Seed independent of PYTHONHASHSEED."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8"))


def load_piaf_rows(parquet_path: str | Path) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    rows = []
    for r in df.itertuples(index=False):
        answers = [str(a) for a in r.answers["text"] if str(a).strip()]
        rows.append(
            {
                "id": str(r.id),
                "title": str(r.title),
                "context": str(r.context),
                "question": str(r.question),
                "answers": answers,
            }
        )
    return rows


def build_cases(
    rows: list[dict],
    n: int = 300,
    n_distractors: int = 5,
    seed: int = 0,
    max_context_chars: int = 1200,
) -> list[Case]:
    """Sample `n` answerable questions (one per paragraph, answer present verbatim in it).

    Paragraphs longer than `max_context_chars` are skipped to keep prompts short enough for a
    small local GPU. Each case gets `n_distractors` paragraphs from *other* articles.
    """
    usable = [
        r
        for r in rows
        if r["answers"]
        and r["answers"][0] in r["context"]
        and len(r["context"]) <= max_context_chars
        and len(r["answers"][0]) <= 60
    ]
    by_context: dict[str, dict] = {}
    for r in sorted(usable, key=lambda r: r["id"]):
        by_context.setdefault(r["context"], r)
    pool = sorted(by_context.values(), key=lambda r: r["id"])
    rng = random.Random(seed)
    rng.shuffle(pool)
    chosen = pool[:n]
    paragraphs = sorted({(r["title"], r["context"]) for r in rows if len(r["context"]) <= 1200})
    cases = []
    for r in chosen:
        crng = random.Random(stable_seed(seed, r["id"]))
        others = [p for t, p in paragraphs if t != r["title"]]
        distractors = tuple(crng.sample(others, n_distractors))
        cases.append(
            Case(r["id"], r["title"], r["question"], tuple(r["answers"]), r["context"], distractors)
        )
    return cases


def save_cases(cases: list[Case], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_cases(path: str | Path) -> list[Case]:
    with open(path, encoding="utf-8") as f:
        return [Case.from_dict(json.loads(line)) for line in f if line.strip()]
