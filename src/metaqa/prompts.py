"""Prompt templates for the RAG reader under test."""

from __future__ import annotations

from .text import ABSTAIN

PROMPTS = {
    # the reference prompt: extractive answer, explicit abstention instruction
    "strict": (
        "Tu réponds à une question en t'appuyant uniquement sur les passages fournis. "
        "Réponds par le plus court extrait d'un passage qui répond, copié mot pour mot, "
        "sans phrase. Si la réponse n'est dans aucun passage, réponds exactement : "
        f"{ABSTAIN}"
    ),
    # a plausible 'simplification' of the prompt that drops the abstention instruction
    "lenient": (
        "Tu réponds à une question en t'aidant des passages fournis. "
        "Réponds de façon très courte, sans phrase."
    ),
}


def user_turn(passages: tuple[str, ...] | list[str], question: str) -> str:
    blocks = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return f"Passages :\n{blocks}\n\nQuestion : {question}\nRéponse :"


def messages(prompt: str, passages: tuple[str, ...] | list[str], question: str) -> list[dict]:
    return [
        {"role": "system", "content": PROMPTS[prompt]},
        {"role": "user", "content": user_turn(passages, question)},
    ]
