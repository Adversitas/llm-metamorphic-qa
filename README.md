# llm-metamorphic-qa: metamorphic tests and a CI regression gate for a local-LLM RAG reader

[![CI](https://github.com/Adversitas/llm-metamorphic-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Adversitas/llm-metamorphic-qa/actions/workflows/ci.yml)

Accuracy on a labelled test set tells you how often a RAG reader is right. It does not tell you
whether the answer survives harmless changes (passages in another order, a typo in the
question), whether the model abstains when the answer is not retrieved, or whether it reads the
passage rather than its memory. **Metamorphic testing** checks exactly that, without new labels:
each test case is transformed, and the output of the transformed input must stand in a known
relation to the original output.

`metaqa` applies five metamorphic relations to **300 real French questions from PIAF**
(Etalab), answered by **Qwen2.5-0.5B / 1.5B-Instruct** running locally, and turns the paired
results into a **regression gate** (exact one-sided McNemar test) that can fail a CI job when a
model or prompt change makes the reader less robust.

## Results (measured on an RTX 4060 Laptop GPU, greedy decoding, 1,800 prompts per configuration)

Rates with 95 % bootstrap intervals, 300 cases. "Violation" = the relation is broken.

| metric | q05-strict | q15-strict | q15-lenient |
|---|---|---|---|
| accuracy on the source input (F1 >= 0.5) | 39.3% (34.0-45.0) | 55.3% (50.0-61.0) | 63.7% (58.3-69.3) |
| passages reordered -> answer changes | 39.0% (33.7-44.7) | 24.3% (19.7-29.7) | 21.7% (17.0-26.7) |
| +3 irrelevant passages -> answer changes | 42.3% (36.7-48.0) | 26.7% (22.0-31.7) | 19.3% (15.0-24.0) |
| noisy question -> answer changes | 39.3% (33.7-45.0) | 23.0% (18.7-27.7) | 18.3% (14.0-23.0) |
| answer passage removed -> no abstention | 18.7% (14.3-23.3) | 2.7% (1.0-4.7) | **77.7% (72.7-82.0)** |
| answer edited in passage -> new value not returned | 75.7% (70.7-80.7) | 65.0% (59.7-70.3) | 62.3% (56.7-67.7) |
| ... same, among cases answered correctly on source | 54.2% (44.9-63.6) | 44.6% (37.4-52.4) | 47.6% (40.3-55.0) |
| ... and the original (memorised) value returned | 1.7% (0.3-3.3) | 4.7% (2.3-7.0) | 6.7% (4.0-9.7) |
| correct on source, but >= 1 invariance violation | 50.0% (40.7-58.5) | 37.4% (30.1-44.6) | 20.9% (15.2-26.7) |

`q05` / `q15` = Qwen2.5-0.5B / 1.5B-Instruct. `strict` = extractive prompt that tells the model
to answer `INCONNU` when no passage contains the answer; `lenient` = a shorter, "simplified"
prompt without that instruction.

**Regression gate** (`metaqa gate baseline candidate`, one-sided exact McNemar on paired cases,
alpha = 0.05, minimum effect 1 point):

| change | verdict | what the gate saw |
|---|---|---|
| model upgrade 0.5B -> 1.5B (strict prompt) | **PASS** | every relation improves (e.g. abstention violations 18.7% -> 2.7%, delta -16.0 pts, 95% CI -21.0 to -11.3) |
| prompt simplification strict -> lenient (1.5B) | **FAIL** | abstention violations 2.7% -> 77.7% (+75.0 pts, 95% CI +70.0 to +79.7, p < 1e-6); everything else is equal or better |

What the numbers say:

1. **Accuracy alone would ship the wrong prompt.** The lenient prompt is *more* accurate
   (63.7% vs 55.3%, +8.3 pts, CI +4.0 to +12.7) and *more* stable under reordering and noise,
   but when the answer passage is missing it still answers in about three cases out of four
   (77.7% measured, about 74% after the hand check below): an answer from a distractor or from
   memory instead of a refusal. Only the `drop_gold` relation catches this, and the gate fails
   the change.
2. **Being right is not being stable.** With the strict 1.5B reader, 37% of the questions it
   answers correctly change answer under at least one harmless transformation (50% for 0.5B).
   Reordering the same three passages alone changes 24% of answers.
3. **Context-following is weak, not memorisation.** When the answer span is replaced by another
   value in the passage, the 1.5B reader returns the new value in only ~55% of the cases it had
   answered correctly; but it returns the *original* value in under 5%: it mostly gets confused
   by the edited passage (the substitutes are of the same surface kind but not always plausible,
   see Limitations), rather than overriding it from memory.
4. Bigger is better on every relation here: the 0.5B → 1.5B gate passes with all deltas
   negative (fewer violations).

GPU time for 1,800 prompts: 206 s (0.5B, batch 32), 630 s (1.5B lenient, batch 16), 2,062 s
(1.5B strict, batch 16; much slower than the identical-size lenient run, probably GPU memory
spilling to shared memory on the longest batches, so this timing is not comparable).

## How it works

```mermaid
flowchart LR
    P[PIAF parquet<br/>Etalab] --> B[build: 300 questions<br/>gold paragraph + 5 distractors]
    B --> T[transforms]
    T --> S[source<br/>gold + 2 distractors]
    T --> R1[shuffle]
    T --> R2[+3 distractors]
    T --> R3[noisy question]
    T --> R4[drop gold]
    T --> R5[counterfactual<br/>answer span replaced]
    S & R1 & R2 & R3 & R4 & R5 --> M[local LLM<br/>Qwen2.5 0.5B / 1.5B<br/>greedy, batched]
    M --> V[relations -> per-case verdicts<br/>results/runs/*.verdicts.jsonl]
    V --> SUM[summary: rates + bootstrap CI]
    V --> G{gate: exact McNemar<br/>baseline vs candidate}
    G -->|regression| FAIL[exit 1: CI fails]
    G -->|no regression| PASS[exit 0]
```

| relation | follow-up input | must hold |
|---|---|---|
| `shuffle` | the same 3 passages, gold moved to another position | same answer as source |
| `distractors` | 3 more paragraphs from other articles inserted | same answer as source |
| `noisy_q` | question lower-cased, accents and punctuation removed, two letters swapped | same answer as source |
| `drop_gold` | gold paragraph replaced by another distractor | answer is `INCONNU` |
| `counterfact` | every whole-word occurrence of the answer replaced by a same-kind value (digits shifted, or another case's answer with the same capitalisation and length) | answer is the new value |

"Same answer" = same normalised text or token F1 >= 0.5 (accents, articles and punctuation
removed); abstentions only match abstentions. Each case and transformation is seeded with a
CRC32 of the case id, so the test set is identical on every machine.

Code: `src/metaqa/` — `data.py` (PIAF cases), `transforms.py`, `relations.py`, `runner.py`
(Hugging Face generation, left padding, longest prompts first), `stats.py` (bootstrap, exact
McNemar), `report.py` (summary, gate, markdown), `cli.py`.

## Run it

```bash
pip install -e ".[dev]"            # tests, summary and gate: numpy only
metaqa check                        # recompute every number above from results/runs/*.verdicts.jsonl
metaqa gate results/runs/q15-strict.verdicts.jsonl results/runs/q15-lenient.verdicts.jsonl  # exit 1

# full pipeline (GPU)
pip install -e ".[models]"
metaqa build path/to/piaf/train-00000-of-00001.parquet --n 300   # AgentPublic/piaf, plain_text
metaqa run --batch-size 16          # 3 configurations x 1,800 prompts
metaqa rescore                      # recompute verdicts from saved outputs (no GPU)
metaqa report
pytest -q && ruff check . && ruff format --check .
```

CI (GitHub Actions, Python 3.10 and 3.12) runs ruff, the 18 tests, `metaqa check` (recomputes
the summary and both gates from the committed verdicts and fails on any difference), and a gate
demo that must pass for the model upgrade and must fail for the prompt simplification.

To use the gate on your own reader: produce one verdict row per case (`case_id`,
`source_correct`, one boolean per relation) for the baseline and the candidate, then call
`metaqa gate`.

## Limitations

- One dataset (PIAF, French Wikipedia), 300 questions, one seed for the case sample, and only
  paragraphs up to 1,200 characters (to fit the GPU).
- Distractors are random paragraphs from other articles: easier than real retrieval
  neighbours, so invariance violations are probably a *lower* bound.
- Counterfactual substitutes are matched on surface form only (digits, capitalisation,
  length), not on entity type: some edited passages read oddly ("Inter" -> "à bord"), which
  inflates `counterfact` violations. The "kept original" rate is the cleaner signal.
- The abstention detector is a list of patterns (`INCONNU`, "pas de réponse", "non spécifié",
  "désolé"...). The strict prompt answers `INCONNU`; the lenient prompt refuses in free text,
  and a first version of the detector missed those refusals (it reported 99% violations).
  The patterns were extended from the observed outputs, then I read 40 random lenient
  `drop_gold` outputs still counted as answers: 2 were refusals ("ne contient aucun[e]
  information", "la réponse n'est pas directement donnée"), so the true rate is about 74%
  rather than 77.7%. The gate verdict does not depend on this.
- "Same answer" uses token F1 >= 0.5, a heuristic; a semantic judge could change the invariance
  rates by a few points.
- Small models only (0.5B, 1.5B); larger models were not run on this 8 GB GPU.

## En bref (FR)

`metaqa` teste un lecteur RAG (LLM local Qwen2.5 0.5B / 1.5B) par **tests métamorphiques** sur
300 vraies questions françaises de PIAF, sans nouvelles annotations : passages réordonnés,
distracteurs ajoutés, question bruitée (minuscules, sans accents, faute de frappe) doivent
donner la même réponse ; sans le passage de la réponse, le modèle doit répondre `INCONNU` ; si
la réponse est modifiée dans le passage, il doit renvoyer la nouvelle valeur. Résultats mesurés :
le 1.5B change de réponse dans 23 à 27 % des cas sous ces transformations anodines, et 37 % de
ses bonnes réponses ne sont pas stables. Un prompt « simplifié » sans consigne d'abstention
semble meilleur en exactitude (63,7 % contre 55,3 %) mais répond quand même dans environ trois
cas sur quatre quand la réponse manque (77,7 % mesuré, environ 74 % après relecture manuelle) : la **porte de régression** (test exact de McNemar
apparié, intégrable en CI) le rejette, alors qu'elle accepte le passage du 0.5B au 1.5B.

## License

MIT. PIAF is published by Etalab (see the AgentPublic/piaf dataset card); its paragraphs are not
redistributed here. `results/runs/*.outputs.jsonl` contains only case ids, the transformation
name, the model's short answer and, for counterfactuals, the substituted value.
