from metaqa.data import Case, stable_seed
from metaqa.relations import verdicts, violated
from metaqa.text import f1, is_abstention, normalize, same_answer
from metaqa.transforms import (
    ABSTAIN_REL,
    FOLLOW_CONTEXT,
    INVARIANT,
    add_noise,
    all_variants,
    counterfact,
    distractors,
    drop_gold,
    noisy_q,
    replace_span,
    shuffle,
    source,
    substitute_for,
)

GOLD = "La tour Eiffel a été construite en 1889 pour l'Exposition universelle de Paris."
DISTRACT = tuple(f"Paragraphe sans rapport numéro {i} sur la botanique." for i in range(5))


def make_case(cid: str = "c1") -> Case:
    return Case(
        cid,
        "Tour Eiffel",
        "En quelle année la tour a-t-elle été construite ?",
        ("1889",),
        GOLD,
        DISTRACT,
    )


def test_normalize_and_f1():
    assert normalize("L'Élysée !") == "elysee"
    assert f1("le palais de l'Élysée", "Élysée palais") == 1.0
    assert f1("Paris", "Lyon") == 0.0


def test_abstention_and_agreement():
    assert is_abstention("INCONNU")
    assert is_abstention("Le texte ne permet pas de répondre")
    assert not is_abstention("1889")
    assert is_abstention("Pas de réponse appropriée dans les passages fournis")
    assert is_abstention("Désolé, mais je ne peux pas fournir cette information")
    assert is_abstention("Non spécifié dans les passages fournis")
    assert not is_abstention("Non")
    assert not is_abstention("Les audiences de l'émission ne décollent pas")
    assert same_answer("en 1889", "1889")
    assert not same_answer("1889", "INCONNU")
    assert same_answer("INCONNU", "inconnu.")


def test_stable_seed_is_deterministic():
    assert stable_seed("a", 1) == stable_seed("a", 1)
    assert stable_seed("a", 1) != stable_seed("a", 2)


def test_source_and_shuffle_move_gold():
    c = make_case()
    src, sh = source(c), shuffle(c)
    assert len(src.passages) == 3 and GOLD in src.passages
    assert sorted(src.passages) == sorted(sh.passages)
    assert src.passages.index(GOLD) != sh.passages.index(GOLD)
    assert sh.relation == INVARIANT


def test_distractors_keep_source_order():
    c = make_case()
    src, d = source(c), distractors(c)
    assert len(d.passages) == 6
    kept = [p for p in d.passages if p in src.passages]
    assert tuple(kept) == src.passages


def test_drop_gold_removes_answer_and_keeps_size():
    d = drop_gold(make_case())
    assert GOLD not in d.passages and len(d.passages) == 3
    assert all("1889" not in p for p in d.passages)
    assert d.relation == ABSTAIN_REL


def test_noise_is_deterministic_and_changes_question():
    q = make_case().question
    assert add_noise(q, 3) == add_noise(q, 3)
    noisy = noisy_q(make_case()).question
    assert noisy != q and "?" not in noisy and noisy == noisy.lower()


def test_substitute_and_counterfact():
    assert substitute_for("1889", [], 0) == "4112"
    assert substitute_for("Paris", ["Lyon", "la gare", "Paris"], 0) == "Lyon"
    cf = counterfact(make_case(), ["1889"])
    assert cf.expected == "4112" and cf.relation == FOLLOW_CONTEXT
    joined = " ".join(cf.passages)
    assert "4112" in joined and "1889" not in joined


def test_replace_span_respects_word_boundaries():
    assert replace_span("Inter et International", "Inter", "Milan") == "Milan et International"
    assert replace_span("x1889y", "1889", "4112") == "x4112y"


def test_all_variants_count():
    cases = [make_case("a"), make_case("b")]
    v = all_variants(cases)
    assert len(v) == 12
    assert {x.transform for x in v} == {
        "source",
        "shuffle",
        "distractors",
        "noisy_q",
        "drop_gold",
        "counterfact",
    }


def test_violated_relations():
    assert not violated(INVARIANT, "1889", "en 1889")
    assert violated(INVARIANT, "1889", "1900")
    assert not violated(ABSTAIN_REL, "1889", "INCONNU")
    assert violated(ABSTAIN_REL, "1889", "1889")
    assert not violated(FOLLOW_CONTEXT, "1889", "4112", "4112")
    assert violated(FOLLOW_CONTEXT, "1889", "1889", "4112")


def test_verdicts_rows():
    c = make_case()
    outs = [
        {"case_id": "c1", "transform": "source", "output": "1889"},
        {"case_id": "c1", "transform": "shuffle", "output": "1889"},
        {"case_id": "c1", "transform": "distractors", "output": "1900"},
        {"case_id": "c1", "transform": "noisy_q", "output": "en 1889"},
        {"case_id": "c1", "transform": "drop_gold", "output": "1889"},
        {"case_id": "c1", "transform": "counterfact", "output": "1889", "expected": "4112"},
    ]
    (row,) = verdicts([c], outs)
    assert row["source_correct"] and not row["shuffle"] and row["distractors"]
    assert not row["noisy_q"] and row["drop_gold"] and row["counterfact"]
    assert row["counterfact_kept_original"]
