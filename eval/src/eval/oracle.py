"""Oracle speaker routing implementation for evaluation upper-bound analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

from retrieval.speaker_router import RoutingDecision

if TYPE_CHECKING:
    from collections.abc import Iterable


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

    for eid in evidence_ids:
        speaker = turn_speaker_map.get(eid)
        if speaker and speaker not in seen:
            matched_speakers.append(speaker)
            seen.add(speaker)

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
