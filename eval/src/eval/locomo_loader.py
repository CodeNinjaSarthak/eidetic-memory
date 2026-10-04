"""LoCoMo dataset loader and turn speaker mapping utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_LOCOMO_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "locomo10.json"

CATEGORIES = {
    1: "Single-hop",
    2: "Temporal",
    3: "Multi-hop",
    4: "Open-domain",
    5: "Adversarial",
}


def load_locomo_dataset(filepath: str | Path | None = None) -> list[dict[str, Any]]:
    """Load LoCoMo dataset JSON file.

    Args:
        filepath: Path to locomo JSON file. Defaults to eval/data/locomo10.json.

    Returns:
        List of conversation sample dicts.
    """
    target_path = Path(filepath) if filepath else DEFAULT_LOCOMO_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"LoCoMo dataset file not found at {target_path}")

    with open(target_path, encoding="utf-8") as f:
        data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Expected LoCoMo dataset to be a JSON array")
        return data


def build_turn_speaker_map(conversation: dict[str, Any]) -> dict[str, str]:
    """Build a mapping from turn ID (dia_id) to speaker name for a conversation.

    Args:
        conversation: Conversation dictionary from LoCoMo dataset.

    Returns:
        Dict mapping turn dia_id (e.g. "D1:3") to speaker name (e.g. "Caroline").
    """
    turn_map: dict[str, str] = {}
    for key, value in conversation.items():
        if key.startswith("session_") and isinstance(value, list):
            for turn in value:
                if isinstance(turn, dict) and "dia_id" in turn and "speaker" in turn:
                    turn_map[str(turn["dia_id"])] = str(turn["speaker"])
    return turn_map


def extract_qa_entries(
    dataset: list[dict[str, Any]],
    include_adversarial: bool = True,
) -> list[dict[str, Any]]:
    """Extract all QA entries from LoCoMo dataset with turn-speaker mapping.

    Args:
        dataset: Loaded LoCoMo dataset.
        include_adversarial: Whether to include category 5 (Adversarial) entries.

    Returns:
        List of QA entry dicts containing question_id, sample_id, question, answer,
        gold_evidence_ids, category, category_label, turn_speaker_map.
    """
    qa_entries: list[dict[str, Any]] = []

    for sample in dataset:
        sample_id = sample.get("sample_id", "unknown_sample")
        conversation = sample.get("conversation", {})
        turn_map = build_turn_speaker_map(conversation)

        qa_list = sample.get("qa", [])
        for q_idx, qa in enumerate(qa_list):
            cat_id = qa.get("category", 1)
            if not include_adversarial and cat_id == 5:
                continue

            evidence = qa.get("evidence", [])
            if isinstance(evidence, str):
                evidence = [evidence]
            evidence_ids = [str(e) for e in evidence if e]

            q_id = qa.get("id") or f"{sample_id}_q{q_idx + 1}"

            ans = qa.get("answer", "")
            if int(cat_id) == 5:
                ans = ""
            adv_ans = qa.get("adversarial_answer")

            qa_entries.append(
                {
                    "question_id": str(q_id),
                    "sample_id": str(sample_id),
                    "question": str(qa.get("question", "")),
                    "answer": ans,
                    "adversarial_answer": adv_ans if adv_ans is not None else qa.get("adversarial"),
                    "gold_evidence_ids": evidence_ids,
                    "category": int(cat_id),
                    "category_label": CATEGORIES.get(cat_id, f"Category_{cat_id}"),
                    "turn_speaker_map": turn_map,
                }
            )

    return qa_entries
