"""Unit tests for deterministic SpeakerRouter and RoutingDecision."""

from __future__ import annotations

import pytest

from retrieval.speaker_router import (
    RoutingDecision,
    SpeakerRouter,
    route_speaker_query,
)


def test_explicit_single_speaker():
    """Requirement 10A: Query explicitly mentioning one speaker routes to that speaker."""
    router = SpeakerRouter()
    query = "What did Alice say about the project?"
    available = ["Alice", "Bob"]

    decision = router.route(query, available)

    assert decision == RoutingDecision(mode="speaker", speakers=["Alice"])


def test_multiple_speakers():
    """Requirement 10B: Query mentioning multiple speakers routes to all matched speakers."""
    router = SpeakerRouter()
    query = "What did Alice and Bob discuss yesterday?"
    available = ["Alice", "Bob", "Charlie"]

    decision = router.route(query, available)

    assert decision == RoutingDecision(mode="speaker", speakers=["Alice", "Bob"])


def test_no_speaker_mentions():
    """Requirement 10C: Query without speaker mentions routes to global mode."""
    router = SpeakerRouter()
    query = "What happened yesterday during the team update?"
    available = ["Alice", "Bob"]

    decision = router.route(query, available)

    assert decision == RoutingDecision(mode="global", speakers=[])


def test_case_insensitive_matching():
    """Requirement 10D: Speaker matching is case insensitive."""
    router = SpeakerRouter()
    query = "What did alice say?"
    available = ["Alice", "Bob"]

    decision = router.route(query, available)

    assert decision == RoutingDecision(mode="speaker", speakers=["Alice"])


def test_substring_safety_ann_not_anna():
    """Requirement 10E: Substring matches like 'Ann' inside 'Anna' do not trigger false positives."""
    router = SpeakerRouter()
    query_1 = "What did Anna mention?"
    available_1 = ["Ann"]

    decision_1 = router.route(query_1, available_1)
    assert decision_1 == RoutingDecision(mode="global", speakers=[])

    query_2 = "What did Ann mention?"
    available_2 = ["Anna"]

    decision_2 = router.route(query_2, available_2)
    assert decision_2 == RoutingDecision(mode="global", speakers=[])


def test_pronoun_safety():
    """Requirement 10F: Pronouns like 'she', 'he', 'they', 'her', 'him' do not infer speaker routing."""
    router = SpeakerRouter()
    queries = [
        "What did she say about the design?",
        "Did he finish the report?",
        "What did they present?",
        "Did you ask her?",
        "Give him the update",
    ]
    available = ["Alice", "Bob"]

    for q in queries:
        decision = router.route(q, available)
        assert decision == RoutingDecision(mode="global", speakers=[]), f"Failed on query: {q}"


def test_empty_available_speakers():
    """Empty available_speakers list defaults to global routing mode."""
    router = SpeakerRouter()
    decision = router.route("What did Alice say?", [])

    assert decision == RoutingDecision(mode="global", speakers=[])


def test_functional_route_speaker_query_helper():
    """Standalone route_speaker_query helper returns identical decision."""
    decision = route_speaker_query("Alice and Bob plan", ["Alice", "Bob", "Charlie"])
    assert decision == RoutingDecision(mode="speaker", speakers=["Alice", "Bob"])
