"""Unit tests for session-level temporal relevance scoring."""

from datetime import UTC, datetime, timedelta, timezone
import pytest

from retrieval.temporal import (
    NEUTRAL_TEMPORAL_SCORE,
    TemporalAnchor,
    compute_session_temporal_score,
    extract_temporal_anchor,
    parse_datetime_str,
)
from storage.models import MemoryFact


def test_parse_datetime_str():
    """Test parsing various datetime formats and handling invalid inputs."""
    # ISO string
    dt = parse_datetime_str("2023-05-15T14:30:00Z")
    assert dt == datetime(2023, 5, 15, 14, 30, 0, tzinfo=UTC)

    # Date string
    dt2 = parse_datetime_str("2023-05-15")
    assert dt2 == datetime(2023, 5, 15, 0, 0, 0, tzinfo=UTC)

    # Already datetime
    now_dt = datetime.now(UTC)
    assert parse_datetime_str(now_dt) == now_dt

    # Invalid / None inputs
    assert parse_datetime_str(None) is None
    assert parse_datetime_str("") is None
    assert parse_datetime_str("invalid date string") is None


def test_exact_same_session_date():
    """Test score when memory source timestamp is within the target anchor range."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What did I discuss on 2023-05-15?"
    fact = MemoryFact(
        user_id="user1",
        content="Discussed project plan",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},
    )

    score = compute_session_temporal_score(fact, query, reference_time=ref_time)
    assert score == 1.0


def test_nearby_date():
    """Test score for nearby date outside target window (exponential decay)."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What happened on 2023-05-15?"
    # Memory is 2 days later (2023-05-17)
    fact = MemoryFact(
        user_id="user1",
        content="Went for a walk",
        metadata={"source_timestamp": "2023-05-17T00:00:00Z"},
    )

    score = compute_session_temporal_score(fact, query, reference_time=ref_time, half_life_days=7.0)
    # End of target window is 2023-05-15 23:59:59.999999. Distance to 2023-05-17 00:00:00 is ~1 day.
    assert 0.8 < score < 1.0


def test_clearly_distant_date():
    """Test score for clearly distant date."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What happened on 2023-05-15?"
    # Memory is 180 days later
    fact = MemoryFact(
        user_id="user1",
        content="Old event",
        metadata={"source_timestamp": "2023-11-15T00:00:00Z"},
    )

    score = compute_session_temporal_score(fact, query, reference_time=ref_time, half_life_days=7.0)
    assert score < 0.01


def test_relative_temporal_expressions():
    """Test relative temporal expressions with explicit reference time."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)  # Monday May 15 2023

    # "yesterday" -> May 14 2023
    anchor_yesterday = extract_temporal_anchor("What did I do yesterday?", reference_time=ref_time)
    assert anchor_yesterday is not None
    assert anchor_yesterday.expression == "yesterday"
    assert anchor_yesterday.start_dt.day == 14

    score_yesterday = compute_session_temporal_score(
        "2023-05-14T15:00:00Z",
        "What did I do yesterday?",
        reference_time=ref_time,
    )
    assert score_yesterday == 1.0

    # "last week" -> previous week range
    anchor_last_week = extract_temporal_anchor("Where did I go last week?", reference_time=ref_time)
    assert anchor_last_week is not None
    assert anchor_last_week.expression == "last week"

    score_last_week = compute_session_temporal_score(
        "2023-05-10T10:00:00Z",  # Wednesday of previous week
        "Where did I go last week?",
        reference_time=ref_time,
    )
    assert score_last_week == 1.0

    # "recently" -> past 30 days window
    anchor_recently = extract_temporal_anchor("What did I buy recently?", reference_time=ref_time)
    assert anchor_recently is not None
    assert anchor_recently.expression == "recently"
    score_recently = compute_session_temporal_score(
        "2023-05-01T10:00:00Z",
        "What did I buy recently?",
        reference_time=ref_time,
    )
    assert score_recently == 1.0


def test_query_with_no_temporal_expression():
    """Test that queries with no temporal expression return neutral score."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What is my favorite food?"
    fact = MemoryFact(
        user_id="user1",
        content="Likes pizza",
        metadata={"source_timestamp": "2023-05-15T10:00:00Z"},
    )

    score = compute_session_temporal_score(fact, query, reference_time=ref_time)
    assert score == NEUTRAL_TEMPORAL_SCORE
    assert score == 0.5


def test_missing_or_invalid_source_timestamp():
    """Test score when fact source_timestamp is missing or invalid."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What did I do yesterday?"

    # Missing source_timestamp
    fact_no_ts = MemoryFact(
        user_id="user1",
        content="Visited park",
        metadata={},
    )
    assert compute_session_temporal_score(fact_no_ts, query, reference_time=ref_time) == NEUTRAL_TEMPORAL_SCORE

    # Invalid source_timestamp string
    fact_invalid_ts = MemoryFact(
        user_id="user1",
        content="Visited park",
        metadata={"source_timestamp": "invalid_date_format"},
    )
    assert compute_session_temporal_score(fact_invalid_ts, query, reference_time=ref_time) == NEUTRAL_TEMPORAL_SCORE

    # None fact_or_timestamp
    assert compute_session_temporal_score(None, query, reference_time=ref_time) == NEUTRAL_TEMPORAL_SCORE


def test_timezone_aware_timestamps():
    """Test scoring across timezone-aware and timezone-naive timestamps."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))  # +05:30
    query = "What happened on 2023-05-15?"

    # Memory timestamp in EDT (-04:00)
    fact_edt = MemoryFact(
        user_id="user1",
        content="Meeting",
        metadata={"source_timestamp": "2023-05-15T09:00:00-04:00"},
    )

    score = compute_session_temporal_score(fact_edt, query, reference_time=ref_time)
    assert score == 1.0

    # Naive timestamp string
    score_naive = compute_session_temporal_score("2023-05-15 10:00:00", query, reference_time=ref_time)
    assert score_naive == 1.0


def test_deterministic_output_and_bounds():
    """Test score bounds [0, 1] and determinism."""
    ref_time = datetime(2023, 5, 15, 12, 0, 0, tzinfo=UTC)
    query = "What happened in May 2023?"

    timestamps = [
        "2023-05-01T00:00:00Z",
        "2023-05-15T12:00:00Z",
        "2023-05-31T23:59:59Z",
        "2023-06-01T00:00:00Z",
        "2022-01-01T00:00:00Z",
        "invalid",
    ]

    scores_run1 = [compute_session_temporal_score(ts, query, reference_time=ref_time) for ts in timestamps]
    scores_run2 = [compute_session_temporal_score(ts, query, reference_time=ref_time) for ts in timestamps]

    assert scores_run1 == scores_run2

    for s in scores_run1:
        assert 0.0 <= s <= 1.0


def test_explicit_calendar_dates_parsing():
    """Test various explicit calendar date query formats."""
    ref_time = datetime(2023, 6, 1, 12, 0, 0, tzinfo=UTC)

    # YYYY-MM-DD
    a1 = extract_temporal_anchor("Did I see Bob on 2023-05-15?", reference_time=ref_time)
    assert a1 is not None and a1.start_dt.day == 15 and a1.start_dt.month == 5 and a1.start_dt.year == 2023

    # MM/DD/YYYY
    a2 = extract_temporal_anchor("Event on 05/15/2023", reference_time=ref_time)
    assert a2 is not None and a2.start_dt.day == 15 and a2.start_dt.month == 5 and a2.start_dt.year == 2023

    # Month DD, YYYY
    a3 = extract_temporal_anchor("What happened on May 15, 2023?", reference_time=ref_time)
    assert a3 is not None and a3.start_dt.day == 15 and a3.start_dt.month == 5 and a3.start_dt.year == 2023

    # Month YYYY
    a4 = extract_temporal_anchor("Trip in May 2023", reference_time=ref_time)
    assert a4 is not None and a4.anchor_type == "month" and a4.start_dt.month == 5

    # Standalone YYYY
    a5 = extract_temporal_anchor("Project in 2022", reference_time=ref_time)
    assert a5 is not None and a5.anchor_type == "year" and a5.start_dt.year == 2022
