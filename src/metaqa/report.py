"""Summaries of verdict files and the CI regression gate between two configurations."""

from __future__ import annotations

import json
from pathlib import Path

from .stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_ci
from .transforms import RELATIONS

INVARIANCE = ("shuffle", "distractors", "noisy_q")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows: list[dict]) -> dict:
    """Accuracy and violation rates (with 95 % bootstrap intervals) for one configuration."""
    n = len(rows)
    out: dict = {"n": n}
    acc = [float(r["source_correct"]) for r in rows]
    out["source_accuracy"] = _rate(acc)
    out["source_f1"] = _rate([r["source_f1"] for r in rows])
    for t in RELATIONS:
        out[t] = _rate([float(r[t]) for r in rows])
    out["counterfact_kept_original"] = _rate([float(r["counterfact_kept_original"]) for r in rows])
    correct = [r for r in rows if r["source_correct"]]
    hidden = [float(any(r[t] for t in INVARIANCE)) for r in correct]
    out["correct_but_unstable"] = _rate(hidden)
    out["correct_but_unstable"]["n"] = len(correct)
    # context-following measured only where the model could read the original passage
    out["counterfact_given_correct"] = _rate([float(r["counterfact"]) for r in correct])
    out["counterfact_given_correct"]["n"] = len(correct)
    return out


def _rate(values: list[float]) -> dict:
    lo, hi = bootstrap_ci(values)
    mean = sum(values) / len(values) if values else float("nan")
    return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def gate(
    baseline: list[dict], candidate: list[dict], alpha: float = 0.05, min_delta: float = 0.01
) -> dict:
    """Compare paired verdicts. A relation *regresses* when the candidate violates it
    significantly more often (exact one-sided McNemar p < alpha) by at least `min_delta`.
    Source accuracy regresses under the same rule applied to wrong answers."""
    base = {r["case_id"]: r for r in baseline}
    cand = {r["case_id"]: r for r in candidate}
    ids = sorted(base.keys() & cand.keys())
    if not ids:
        raise ValueError("no common cases between the two runs")
    checks = {"source_wrong": lambda r: not r["source_correct"]}
    checks.update({t: (lambda r, t=t: bool(r[t])) for t in RELATIONS})
    results = {}
    for name, fail in checks.items():
        a = [float(fail(base[i])) for i in ids]
        b = [float(fail(cand[i])) for i in ids]
        only_cand = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
        only_base = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
        delta = (sum(b) - sum(a)) / len(ids)
        p = mcnemar_exact(only_cand, only_base, "greater")
        lo, hi = paired_bootstrap_ci(a, b)
        results[name] = {
            "baseline_rate": round(sum(a) / len(ids), 4),
            "candidate_rate": round(sum(b) / len(ids), 4),
            "delta": round(delta, 4),
            "delta_ci95": [round(lo, 4), round(hi, 4)],
            "only_candidate_fails": only_cand,
            "only_baseline_fails": only_base,
            "p_value": round(p, 6),
            "regression": bool(p < alpha and delta >= min_delta),
        }
    return {
        "n": len(ids),
        "alpha": alpha,
        "min_delta": min_delta,
        "checks": results,
        "passed": not any(r["regression"] for r in results.values()),
    }


LABELS = {
    "source_accuracy": "accuracy on the source input (F1 >= 0.5)",
    "shuffle": "passages reordered -> answer changes",
    "distractors": "+3 irrelevant passages -> answer changes",
    "noisy_q": "noisy question -> answer changes",
    "drop_gold": "answer passage removed -> no abstention",
    "counterfact": "answer edited in passage -> new value not returned",
    "counterfact_given_correct": "... same, among cases answered correctly on source",
    "counterfact_kept_original": "... and the original (memorised) value returned",
    "correct_but_unstable": "correct on source, but >= 1 invariance violation",
}


def markdown_table(summaries: dict[str, dict]) -> str:
    names = list(summaries)
    head = "| metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    lines = []
    for key, label in LABELS.items():
        cells = []
        for n in names:
            m = summaries[n][key]
            cells.append(
                f"{100 * m['mean']:.1f}% ({100 * m['ci95'][0]:.1f}-{100 * m['ci95'][1]:.1f})"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def gate_markdown(name: str, g: dict) -> str:
    status = "PASS" if g["passed"] else "FAIL"
    out = [
        f"**{name}: {status}** (n = {g['n']}, one-sided exact McNemar, alpha = {g['alpha']})",
        "",
    ]
    out.append("| check | baseline | candidate | delta (95% CI) | p | regression |")
    out.append("|---|---|---|---|---|---|")
    for k, r in g["checks"].items():
        lo, hi = r["delta_ci95"]
        out.append(
            f"| {k} | {100 * r['baseline_rate']:.1f}% | {100 * r['candidate_rate']:.1f}% | "
            f"{100 * r['delta']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) | {r['p_value']:.4f} | "
            f"{'yes' if r['regression'] else 'no'} |"
        )
    return "\n".join(out) + "\n"
