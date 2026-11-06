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


SPEAKER_SOURCES = ("gold", "predicted", "wrong", "random", "pool_matched", "pool_matched_gold")


def resolve_pool_matched_turns(
    question_id: str,
    gold_speakers: list[str],
    turn_speaker_map: dict[str, str],
    seed: int = 0,
) -> set[str]:
    """Select a random subset of turns from the whole conversation whose size equals the gold speaker's turn count.

    Seeded deterministically by question_id and seed, independent of speaker identity.
    """
    import random

    gold_set = set(gold_speakers)
    gold_turn_count = sum(1 for spk in turn_speaker_map.values() if spk in gold_set)
    all_turns = sorted(turn_speaker_map.keys())
    if not all_turns:
        return set()
    k = max(1, min(len(all_turns), gold_turn_count if gold_turn_count > 0 else len(all_turns) // 2))
    rng = random.Random(f"{seed}:{question_id}")
    return set(rng.sample(all_turns, k))


def resolve_pool_matched_gold_turns(
    question_id: str,
    gold_evidence_ids: Iterable[str],
    gold_speakers: list[str],
    turn_speaker_map: dict[str, str],
    seed: int = 0,
) -> set[str]:
    """Select gold evidence turns plus random other turns from the conversation until pool size equals the gold speaker's turn count.

    Seeded deterministically by question_id and seed.
    """
    import random

    gold_set = set(gold_speakers)
    gold_turn_count = sum(1 for spk in turn_speaker_map.values() if spk in gold_set)
    all_turns = sorted(turn_speaker_map.keys())
    if not all_turns:
        return set()

    ev_turns = set(_parse_dia_ids(gold_evidence_ids)) & set(turn_speaker_map.keys())
    k = max(
        len(ev_turns),
        min(
            len(all_turns),
            gold_turn_count if gold_turn_count > 0 else len(all_turns) // 2,
        ),
    )

    other_turns = sorted(set(all_turns) - ev_turns)
    needed = max(0, k - len(ev_turns))
    rng = random.Random(f"{seed}:{question_id}")
    sampled_other = rng.sample(other_turns, min(needed, len(other_turns))) if needed > 0 else []
    return ev_turns | set(sampled_other)


def resolve_speakers(
    source: str,
    question: str,
    question_id: str,
    gold_speakers: list[str],
    turn_speaker_map: dict[str, str],
    seed: int = 0,
) -> list[str]:
    """Choose which speakers condition hard/soft/oracle retrieval.

    gold:              gold-evidence speakers (LEAKS gold; upper bound only).
    predicted:         query-only SpeakerRouter (no gold; the practical setting).
    wrong:             speakers NOT in the gold set (causal negative control).
    random:            random speakers, same count as gold (control).
    pool_matched:      random subset of turns matching pool size; speaker list empty.
    pool_matched_gold: gold evidence turns + random turns matching pool size; speaker list empty.
    """
    import random

    from retrieval.speaker_router import route_speaker_query

    if source not in SPEAKER_SOURCES:
        raise ValueError(f"speaker_source must be one of {SPEAKER_SOURCES}, got {source!r}")
    if source in ("pool_matched", "pool_matched_gold"):
        return []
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
