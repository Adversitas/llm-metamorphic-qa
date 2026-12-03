"""Command line: build cases, run models, summarise, and gate a candidate against a baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import report
from .data import build_cases, load_cases, load_piaf_rows, save_cases
from .relations import verdicts
from .transforms import all_variants

CONFIGS = {
    "q05-strict": ("Qwen/Qwen2.5-0.5B-Instruct", "strict"),
    "q15-strict": ("Qwen/Qwen2.5-1.5B-Instruct", "strict"),
    "q15-lenient": ("Qwen/Qwen2.5-1.5B-Instruct", "lenient"),
}
GATES = {
    "model upgrade (q05-strict -> q15-strict)": ("q05-strict", "q15-strict"),
    "prompt simplification (q15-strict -> q15-lenient)": ("q15-strict", "q15-lenient"),
}


def cmd_build(a: argparse.Namespace) -> None:
    cases = build_cases(load_piaf_rows(a.parquet), n=a.n, seed=a.seed)
    save_cases(cases, a.out)
    print(f"{len(cases)} cases -> {a.out}")


def cmd_run(a: argparse.Namespace) -> None:
    from .runner import generate_all, write_jsonl

    cases = load_cases(a.cases)
    variants = all_variants(cases)
    runs = Path(a.results) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for name in a.configs:
        model, prompt = CONFIGS[name]
        print(f"[{name}] {len(variants)} prompts with {model} ({prompt})", flush=True)
        outputs, info = generate_all(variants, model, prompt, batch_size=a.batch_size)
        write_jsonl(outputs, runs / f"{name}.outputs.jsonl")
        write_jsonl(verdicts(cases, outputs), runs / f"{name}.verdicts.jsonl")
        (runs / f"{name}.info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[{name}] done in {info['gpu_seconds']} s", flush=True)


def cmd_rescore(a: argparse.Namespace) -> None:
    """Recompute verdicts from saved model outputs (after a change to the relations)."""
    cases = load_cases(a.cases)
    runs = Path(a.results) / "runs"
    for name in CONFIGS:
        outputs = report.load_jsonl(runs / f"{name}.outputs.jsonl")
        rows = verdicts(cases, outputs)
        with open(runs / f"{name}.verdicts.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} verdicts")


def compute(results: Path) -> tuple[dict, dict]:
    runs = results / "runs"
    verd = {n: report.load_jsonl(runs / f"{n}.verdicts.jsonl") for n in CONFIGS}
    summaries = {n: report.summarize(v) for n, v in verd.items()}
    gates = {g: report.gate(verd[b], verd[c]) for g, (b, c) in GATES.items()}
    return summaries, gates


def cmd_report(a: argparse.Namespace) -> None:
    results = Path(a.results)
    summaries, gates = compute(results)
    (results / "summary.json").write_text(
        json.dumps({"summaries": summaries, "gates": gates}, indent=2), encoding="utf-8"
    )
    md = report.markdown_table(summaries) + "\n"
    md += "\n".join(report.gate_markdown(g, r) for g, r in gates.items())
    (results / "summary.md").write_text(md, encoding="utf-8")
    print(md)


def cmd_check(a: argparse.Namespace) -> None:
    """Recompute every reported number from the committed verdict files."""
    results = Path(a.results)
    saved = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    summaries, gates = compute(results)
    fresh = json.loads(json.dumps({"summaries": summaries, "gates": gates}))
    if fresh != saved:
        print("summary.json does not match the verdict files", file=sys.stderr)
        sys.exit(1)
    print(report.markdown_table(summaries))
    for g, r in gates.items():
        print(report.gate_markdown(g, r))
    print("check: every reported number recomputed from results/runs/*.verdicts.jsonl")


def cmd_gate(a: argparse.Namespace) -> None:
    g = report.gate(
        report.load_jsonl(a.baseline), report.load_jsonl(a.candidate), a.alpha, a.min_delta
    )
    print(report.gate_markdown(f"{a.baseline} -> {a.candidate}", g))
    sys.exit(0 if g["passed"] else 1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="metaqa", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="sample PIAF cases with distractor passages")
    b.add_argument("parquet")
    b.add_argument("--out", default="data/cases.jsonl")
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_build)

    r = sub.add_parser("run", help="generate answers for every variant (needs a GPU)")
    r.add_argument("--cases", default="data/cases.jsonl")
    r.add_argument("--results", default="results")
    r.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    r.add_argument("--batch-size", type=int, default=8)
    r.set_defaults(func=cmd_run)

    rs = sub.add_parser("rescore", help="recompute verdicts from saved outputs (no GPU)")
    rs.add_argument("--cases", default="data/cases.jsonl")
    rs.add_argument("--results", default="results")
    rs.set_defaults(func=cmd_rescore)

    s = sub.add_parser("report", help="write results/summary.json and summary.md")
    s.add_argument("--results", default="results")
    s.set_defaults(func=cmd_report)

    c = sub.add_parser("check", help="recompute the summary from committed verdicts")
    c.add_argument("--results", default="results")
    c.set_defaults(func=cmd_check)

    g = sub.add_parser("gate", help="exit 1 if the candidate regresses on any relation")
    g.add_argument("baseline")
    g.add_argument("candidate")
    g.add_argument("--alpha", type=float, default=0.05)
    g.add_argument("--min-delta", type=float, default=0.01)
    g.set_defaults(func=cmd_gate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
