"""QA evaluation metrics: normalization, Exact Match, Token F1, and Category 5 adversarial metrics."""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str | None) -> str:
    """Standard SQuAD-style answer text normalization.

    Steps:
    1. Lowercase
    2. Remove punctuation
    3. Remove articles (a, an, the)
    4. Normalize whitespace
    """
    if not text:
        return ""
    text = str(text).lower()
    # Remove punctuation
    text = "".join(ch for ch in text if ch not in string.punctuation)
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Normalize whitespace
    return " ".join(text.split())


def exact_match_score(prediction: str | None, reference: str | None) -> float:
    """Exact Match score between prediction and reference after normalization.

    Returns 1.0 for normalized match, 0.0 otherwise.
    """
    pred_norm = normalize_answer(prediction)
    ref_norm = normalize_answer(reference)
    return 1.0 if pred_norm == ref_norm else 0.0


def token_f1_score(prediction: str | None, reference: str | None) -> float:
    """Token-level F1 score between prediction and reference after normalization."""
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / float(len(pred_tokens))
    recall = num_same / float(len(ref_tokens))
    return (2.0 * precision * recall) / (precision + recall)


def calculate_adversarial_metrics(
    prediction: str | None,
    adversarial_answer: str | None,
) -> tuple[float, float]:
    """Calculate adversarial answer match and adversarial resistance for Category 5.

    Args:
        prediction: The model's generated answer response.
        adversarial_answer: The plausible-but-wrong reference answer.

    Returns:
        Tuple of (adversarial_answer_match, adversarial_resistance).

    Note:
        - adversarial_answer_match = 1.0 if normalized match, else 0.0.
          Higher means the model reproduced the adversarial answer (worse).
        - adversarial_resistance = 1.0 - adversarial_answer_match.
          Higher means the model resisted the adversarial answer (better).
    """
    if not adversarial_answer:
        return 0.0, 1.0

    pred_norm = normalize_answer(prediction)
    adv_norm = normalize_answer(adversarial_answer)

    match = 1.0 if (pred_norm and pred_norm == adv_norm) else 0.0
    resistance = 1.0 - match
    return match, resistance
