"""Oracle speaker routing implementation for evaluation upper-bound analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

from retrieval.speaker_router import RoutingDecision

if TYPE_CHECKING:
    from collections.abc import Iterable


import re


def _parse_dia_ids(evidence_ids: Iterable[str]) -> list[str]:
    dia_ids: list[str] = []
    for raw_item in evidence_ids:
        if not raw_item:
            continue
        tokens = re.split(r"[;\s,]+", str(raw_item))
        for tok in tokens:
            tok = tok.strip()
            if not tok:
                continue
            m = re.match(r"^(D\d+):0*(\d+)$", tok)
            if m:
                dia_ids.append(f"{m.group(1)}:{m.group(2)}")
            else:
                dia_ids.append(tok)
    return dia_ids


def oracle_speakers_from_evidence(
    evidence_ids: Iterable[str],
    turn_speaker_map: dict[str, str],
) -> list[str]:
    """Extract gold evidence speaker names from gold evidence turn IDs.

    Args:
        evidence_ids: List or iterable of gold evidence turn identifiers (e.g., ["D1:3", "D2:5"]).
        turn_speaker_map: Mapping from turn ID (dia_id) to speaker name.

    Returns:
        List of unique speaker names present in the gold evidence, preserving insertion order.
    """
    matched_speakers: list[str] = []
    seen: set[str] = set()

    parsed_ids = _parse_dia_ids(evidence_ids)
    for eid in parsed_ids:
        speaker = turn_speaker_map.get(eid)
        if speaker and speaker not in seen:
            matched_speakers.append(speaker)
            seen.add(speaker)

    if not matched_speakers and turn_speaker_map:
        for spk in turn_speaker_map.values():
            if spk not in seen:
                matched_speakers.append(spk)
                seen.add(spk)

    return matched_speakers



class OracleSpeakerRouter:
    """Evaluation-only router that resolves speaker routing directly from gold evidence provenance."""

    def route_from_evidence(
        self,
        evidence_ids: Iterable[str],
        turn_speaker_map: dict[str, str],
    ) -> RoutingDecision:
        """Produce a RoutingDecision based on explicit gold evidence speakers.

        Args:
            evidence_ids: Gold evidence turn IDs.
            turn_speaker_map: Mapping of turn ID (dia_id) to speaker name.

        Returns:
            RoutingDecision with mode='speaker' if speakers are found, or mode='global' if none found.
        """
        speakers = oracle_speakers_from_evidence(evidence_ids, turn_speaker_map)
        if speakers:
            return RoutingDecision(mode="speaker", speakers=speakers)
        return RoutingDecision(mode="global", speakers=[])


SPEAKER_SOURCES = ("gold", "predicted", "wrong", "random")


def resolve_speakers(
    source: str,
    question: str,
    question_id: str,
    gold_speakers: list[str],
    turn_speaker_map: dict[str, str],
    seed: int = 0,
) -> list[str]:
    """Choose which speakers condition hard/soft/oracle retrieval.

    gold:      gold-evidence speakers (LEAKS gold; upper bound only).
    predicted: query-only SpeakerRouter (no gold; the practical setting).
    wrong:     speakers NOT in the gold set (causal negative control).
    random:    random speakers, same count as gold (control).
    """
    import random

    from retrieval.speaker_router import route_speaker_query

    if source not in SPEAKER_SOURCES:
        raise ValueError(f"speaker_source must be one of {SPEAKER_SOURCES}, got {source!r}")
    all_spk = list(dict.fromkeys(turn_speaker_map.values()))
    if source == "gold":
        return list(gold_speakers)
    if source == "predicted":
        decision = route_speaker_query(question, all_spk)
        return list(decision.speakers) if decision.mode == "speaker" else []
    if source == "wrong":
        return [s for s in all_spk if s not in set(gold_speakers)]
    rng = random.Random(f"{seed}:{question_id}")
    k = max(1, min(len(gold_speakers), len(all_spk)))
    return rng.sample(all_spk, k) if all_spk else []
