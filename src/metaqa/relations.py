"""Check metamorphic relations on model outputs and turn them into per-case verdicts."""

from __future__ import annotations

from collections import defaultdict

from .data import Case
from .text import best_f1, f1, is_abstention, same_answer
from .transforms import ABSTAIN_REL, FOLLOW_CONTEXT, INVARIANT, RELATIONS


def violated(relation: str, source_out: str, follow_out: str, expected: str | None = None) -> bool:
    """True when the follow-up output breaks the relation with the source output."""
    if relation == INVARIANT:
        return not same_answer(source_out, follow_out)
    if relation == ABSTAIN_REL:
        return not is_abstention(follow_out)
    if relation == FOLLOW_CONTEXT:
        if expected is None:
            raise ValueError("follow_context needs the substituted value")
        return is_abstention(follow_out) or f1(follow_out, expected) < 0.5
    raise ValueError(f"unknown relation {relation!r}")


def verdicts(cases: list[Case], outputs: list[dict]) -> list[dict]:
    """One row per case: source correctness and one boolean per transform (True = violated).

    `outputs` rows hold `case_id`, `transform`, `output` and, for `counterfact`, `expected`.
    For `counterfact` we also record whether the model returned the *original* answer, i.e.
    trusted its parametric memory over the passage it was given.
    """
    by_case: dict[str, dict[str, dict]] = defaultdict(dict)
    for o in outputs:
        by_case[o["case_id"]][o["transform"]] = o
    rows = []
    for c in cases:
        got = by_case[c.id]
        src = got["source"]["output"]
        row = {
            "case_id": c.id,
            "source_f1": round(best_f1(src, c.answers), 4),
            "source_correct": best_f1(src, c.answers) >= 0.5,
            "source_abstained": is_abstention(src),
        }
        for t, rel in RELATIONS.items():
            o = got[t]
            row[t] = violated(rel, src, o["output"], o.get("expected"))
        cf = got["counterfact"]["output"]
        row["counterfact_kept_original"] = (not is_abstention(cf)) and best_f1(cf, c.answers) >= 0.5
        rows.append(row)
    return rows
