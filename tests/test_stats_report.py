import json

import pytest

from metaqa import cli, report
from metaqa.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_ci
from metaqa.transforms import RELATIONS


def test_mcnemar_exact_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(1 / 32)
    assert mcnemar_exact(0, 5) == 1.0
    assert mcnemar_exact(3, 3, "two-sided") == 1.0
    assert mcnemar_exact(10, 1, "two-sided") == pytest.approx(2 * 12 / 2048)


def test_bootstrap_intervals():
    lo, hi = bootstrap_ci([0.0] * 50 + [1.0] * 50)
    assert lo < 0.5 < hi
    assert bootstrap_ci([1.0, 1.0]) == (1.0, 1.0)
    lo, hi = paired_bootstrap_ci([0.0] * 40, [1.0] * 40)
    assert lo == hi == 1.0


def _row(i: int, **fails) -> dict:
    r = {
        "case_id": f"c{i}",
        "source_f1": 1.0,
        "source_correct": True,
        "source_abstained": False,
        "counterfact_kept_original": False,
    }
    r.update({t: fails.get(t, False) for t in RELATIONS})
    return r


def test_gate_detects_regression_and_passes_identical_runs():
    base = [_row(i) for i in range(100)]
    worse = [_row(i, drop_gold=i < 30) for i in range(100)]
    g = report.gate(base, worse)
    assert not g["passed"] and g["checks"]["drop_gold"]["regression"]
    assert g["checks"]["drop_gold"]["only_candidate_fails"] == 30
    assert report.gate(base, base)["passed"]
    # an improvement is never a regression
    assert report.gate(worse, base)["passed"]


def test_summarize_and_markdown():
    rows = [_row(i, shuffle=i % 4 == 0) for i in range(40)]
    s = report.summarize(rows)
    assert s["n"] == 40 and s["shuffle"]["mean"] == 0.25
    assert s["correct_but_unstable"]["mean"] == 0.25
    md = report.markdown_table({"a": s})
    assert "passages reordered" in md and "25.0%" in md


def test_report_and_check_roundtrip(tmp_path, capsys):
    runs = tmp_path / "runs"
    runs.mkdir()
    for k, name in enumerate(cli.CONFIGS):
        rows = [_row(i, drop_gold=(i < 10 * k)) for i in range(60)]
        with open(runs / f"{name}.verdicts.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    cli.main(["report", "--results", str(tmp_path)])
    cli.main(["check", "--results", str(tmp_path)])
    assert "check: every reported number" in capsys.readouterr().out
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    saved["summaries"]["q05-strict"]["n"] = 1
    (tmp_path / "summary.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["check", "--results", str(tmp_path)])


def test_gate_cli_exit_code(tmp_path):
    base, cand = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    base.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(50)), encoding="utf-8")
    cand.write_text(
        "".join(json.dumps(_row(i, noisy_q=i < 20)) + "\n" for i in range(50)), encoding="utf-8"
    )
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", str(base), str(cand)])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", str(base), str(base)])
    assert e.value.code == 0
