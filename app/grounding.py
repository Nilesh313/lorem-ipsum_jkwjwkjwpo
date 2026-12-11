"""Hallucination check shared by the API comparison and the evaluation.

A grounded answer only names movies that were retrieved from the database. Any other known
title in the answer came from the model's own memory, which is what we want to catch.
"""

import re


def ungrounded_titles(answer: str, movies: list[dict], known_titles: set[str]) -> list[str]:
    retrieved = {m["title"] for m in movies}
    mentioned = {t for t in known_titles
                 if len(t) >= 6 and t not in retrieved and re.search(rf"\b{re.escape(t)}\b", answer)}
    # Ignore titles inside a retrieved title ("Toy Story" inside "Toy Story 2").
    return sorted(t for t in mentioned if not any(t in r for r in retrieved))
