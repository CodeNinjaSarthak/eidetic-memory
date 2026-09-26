"""Adaptive speaker routing module for deterministic query routing based on explicit speaker mentions."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from storage.models import MemoryFact

RoutingMode = Literal["global", "speaker"]


@dataclass(frozen=True)
class RoutingDecision:
    """Explicit routing decision containing routing mode and selected speakers."""

    mode: RoutingMode
    speakers: list[str] = field(default_factory=list)


@dataclass
class AdaptiveRetrievalResult:
    """Result structure returned by adaptive retrieval exposing candidates and routing decision."""

    memories: list[MemoryFact]
    routing_decision: RoutingDecision


class SpeakerRouter:
    """Deterministic rule-based router that detects explicit speaker mentions in queries."""

    def route(
        self, query: str, available_speakers: list[str]
    ) -> RoutingDecision:
        """Identify explicit speaker names mentioned in the query.

        Args:
            query: User search query.
            available_speakers: Known available speaker names in corpus/user scope.

        Returns:
            RoutingDecision with mode='speaker' if matched, or mode='global' if no speaker mentioned.
        """
        if not available_speakers:
            return RoutingDecision(mode="global", speakers=[])

        matched_speakers: list[str] = []
        seen: set[str] = set()

        for speaker in available_speakers:
            if not speaker or speaker in seen:
                continue
            # Match whole word boundaries case-insensitively to prevent substring false positives
            pattern = r"(?<!\w)" + re.escape(speaker) + r"(?!\w)"
            if re.search(pattern, query, re.IGNORECASE):
                matched_speakers.append(speaker)
                seen.add(speaker)

        if matched_speakers:
            return RoutingDecision(mode="speaker", speakers=matched_speakers)

        return RoutingDecision(mode="global", speakers=[])


def route_speaker_query(
    query: str, available_speakers: list[str]
) -> RoutingDecision:
    """Standalone functional interface for deterministic speaker query routing."""
    router = SpeakerRouter()
    return router.route(query, available_speakers)
