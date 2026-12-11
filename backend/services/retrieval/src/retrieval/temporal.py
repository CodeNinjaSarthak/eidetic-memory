"""Session-level temporal relevance scoring module.

Provides deterministic temporal relevance scoring for memory facts based on
comparing session-level source timestamps against explicit or relative temporal
anchors extracted from queries.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from storage.models import MemoryFact

NEUTRAL_TEMPORAL_SCORE: float = 0.5


@dataclass(frozen=True)
class TemporalAnchor:
    """Target time window extracted from a query."""

    start_dt: datetime
    end_dt: datetime
    expression: str
    anchor_type: str  # "relative" | "calendar_date" | "month" | "year"


def normalize_datetime(dt: datetime) -> datetime:
    """Normalize datetime to timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_datetime_str(dt_input: Any) -> datetime | None:
    """Safely parse a datetime object or ISO/date string into a UTC datetime."""
    if dt_input is None:
        return None

    if isinstance(dt_input, datetime):
        return normalize_datetime(dt_input)

    if not isinstance(dt_input, str):
        return None

    dt_str = dt_input.strip()
    if not dt_str:
        return None

    # Try ISO format first
    try:
        dt = datetime.fromisoformat(dt_str)
        return normalize_datetime(dt)
    except (ValueError, TypeError):
        pass

    # Try common explicit date formats
    date_formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
        "%B %Y",
        "%b %Y",
        "%Y-%m",
        "%Y",
    ]

    for fmt in date_formats:
        try:
            dt = datetime.strptime(dt_str, fmt)
            return normalize_datetime(dt)
        except ValueError:
            continue

    return None


_MONTH_MAP = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def extract_temporal_anchor(
    query: str,
    reference_time: datetime | str | None = None,
) -> TemporalAnchor | None:
    """Extract an explicit or relative temporal anchor from a query.

    Args:
        query: Query string to parse.
        reference_time: Conversation/session datetime reference. If None, defaults to current UTC time.

    Returns:
        TemporalAnchor if a temporal expression is found, else None.
    """
    if not query:
        return None

    # Resolve reference time
    ref_dt: datetime
    if reference_time is None:
        ref_dt = datetime.now(UTC)
    elif isinstance(reference_time, str):
        parsed_ref = parse_datetime_str(reference_time)
        ref_dt = parsed_ref if parsed_ref is not None else datetime.now(UTC)
    elif isinstance(reference_time, datetime):
        ref_dt = normalize_datetime(reference_time)
    else:
        ref_dt = datetime.now(UTC)

    query_lower = query.lower()

    # 1. Relative temporal expressions
    rel_patterns = [
        (r"\byesterday\b", "yesterday"),
        (r"\btoday\b", "today"),
        (r"\btomorrow\b", "tomorrow"),
        (r"\blast week\b", "last week"),
        (r"\bthis week\b", "this week"),
        (r"\blast month\b", "last month"),
        (r"\bthis month\b", "this month"),
        (r"\blast year\b", "last year"),
        (r"\bthis year\b", "this year"),
        (r"\brecently\b", "recently"),
    ]

    for pattern, expr in rel_patterns:
        if re.search(pattern, query_lower):
            if expr == "today":
                start = ref_dt.replace(hour=0, minute=0, second=0, microsecond=0)
                end = ref_dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            elif expr == "yesterday":
                target = ref_dt - timedelta(days=1)
                start = target.replace(hour=0, minute=0, second=0, microsecond=0)
                end = target.replace(hour=23, minute=59, second=59, microsecond=999999)
            elif expr == "tomorrow":
                target = ref_dt + timedelta(days=1)
                start = target.replace(hour=0, minute=0, second=0, microsecond=0)
                end = target.replace(hour=23, minute=59, second=59, microsecond=999999)
            elif expr == "this week":
                weekday = ref_dt.weekday()  # Monday is 0, Sunday is 6
                start = (ref_dt - timedelta(days=weekday)).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                end = (start + timedelta(days=6)).replace(
                    hour=23, minute=59, second=59, microsecond=999999
                )
            elif expr == "last week":
                this_week_start = (ref_dt - timedelta(days=ref_dt.weekday())).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                start = this_week_start - timedelta(days=7)
                end = (start + timedelta(days=6)).replace(
                    hour=23, minute=59, second=59, microsecond=999999
                )
            elif expr == "this month":
                start = ref_dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                last_day = calendar.monthrange(ref_dt.year, ref_dt.month)[1]
                end = ref_dt.replace(
                    day=last_day, hour=23, minute=59, second=59, microsecond=999999
                )
            elif expr == "last month":
                prev_month = ref_dt.month - 1 if ref_dt.month > 1 else 12
                prev_year = ref_dt.year if ref_dt.month > 1 else ref_dt.year - 1
                start = datetime(prev_year, prev_month, 1, 0, 0, 0, tzinfo=UTC)
                last_day = calendar.monthrange(prev_year, prev_month)[1]
                end = datetime(prev_year, prev_month, last_day, 23, 59, 59, 999999, tzinfo=UTC)
            elif expr == "this year":
                start = datetime(ref_dt.year, 1, 1, 0, 0, 0, tzinfo=UTC)
                end = datetime(ref_dt.year, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
            elif expr == "last year":
                start = datetime(ref_dt.year - 1, 1, 1, 0, 0, 0, tzinfo=UTC)
                end = datetime(ref_dt.year - 1, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
            elif expr == "recently":
                start = ref_dt - timedelta(days=30)
                end = ref_dt

            return TemporalAnchor(
                start_dt=start,
                end_dt=end,
                expression=expr,
                anchor_type="relative",
            )

    # 2. ISO / standard calendar date patterns (YYYY-MM-DD, YYYY/MM/DD)
    iso_match = re.search(
        r"\b(\d{4})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b", query
    )
    if iso_match:
        year, month, day = map(int, iso_match.groups())
        start = datetime(year, month, day, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=iso_match.group(0),
            anchor_type="calendar_date",
        )

    # US date pattern MM/DD/YYYY
    us_date_match = re.search(
        r"\b(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/(\d{4})\b", query
    )
    if us_date_match:
        month, day, year = map(int, us_date_match.groups())
        start = datetime(year, month, day, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=us_date_match.group(0),
            anchor_type="calendar_date",
        )

    # Month DD, YYYY or DD Month YYYY
    month_names = "|".join(_MONTH_MAP.keys())

    month_day_year_match = re.search(
        rf"\b({month_names})[a-z]*\s+([0-3]?\d)(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
        query_lower,
    )
    if month_day_year_match:
        m_str, d_str, y_str = month_day_year_match.groups()
        month = _MONTH_MAP[m_str[:3]]
        day = int(d_str)
        year = int(y_str)
        start = datetime(year, month, day, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=month_day_year_match.group(0),
            anchor_type="calendar_date",
        )

    day_month_year_match = re.search(
        rf"\b([0-3]?\d)(?:st|nd|rd|th)?\s+({month_names})[a-z]*,?\s+(\d{{4}})\b",
        query_lower,
    )
    if day_month_year_match:
        d_str, m_str, y_str = day_month_year_match.groups()
        month = _MONTH_MAP[m_str[:3]]
        day = int(d_str)
        year = int(y_str)
        start = datetime(year, month, day, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=day_month_year_match.group(0),
            anchor_type="calendar_date",
        )

    # Month YYYY (e.g. "May 2023", "May, 2023") or YYYY-MM
    month_year_match = re.search(
        rf"\b({month_names})[a-z]*,?\s+(\d{{4}})\b", query_lower
    )
    if month_year_match:
        m_str, y_str = month_year_match.groups()
        month = _MONTH_MAP[m_str[:3]]
        year = int(y_str)
        start = datetime(year, month, 1, 0, 0, 0, tzinfo=UTC)
        last_day = calendar.monthrange(year, month)[1]
        end = datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=month_year_match.group(0),
            anchor_type="month",
        )

    iso_month_match = re.search(r"\b(\d{4})-(0[1-9]|1[0-2])\b", query)
    if iso_month_match:
        year, month = map(int, iso_month_match.groups())
        start = datetime(year, month, 1, 0, 0, 0, tzinfo=UTC)
        last_day = calendar.monthrange(year, month)[1]
        end = datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=iso_month_match.group(0),
            anchor_type="month",
        )

    # Standalone Year e.g. "in 2023" or "2023" (restricted to 4-digit years 1900-2099)
    year_match = re.search(r"\b(19\d\d|20\d\d)\b", query)
    if year_match:
        year = int(year_match.group(1))
        start = datetime(year, 1, 1, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
        return TemporalAnchor(
            start_dt=start,
            end_dt=end,
            expression=year_match.group(0),
            anchor_type="year",
        )

    return None


def compute_session_temporal_score(
    fact_or_timestamp: MemoryFact | str | datetime | None,
    query_or_anchor: str | TemporalAnchor | None,
    reference_time: datetime | str | None = None,
    half_life_days: float = 7.0,
    neutral_score: float = NEUTRAL_TEMPORAL_SCORE,
) -> float:
    """Compute deterministic session-level temporal relevance score in [0, 1].

    Args:
        fact_or_timestamp: MemoryFact instance (using metadata['source_timestamp']),
            or an ISO/date string, or a datetime instance.
        query_or_anchor: Query string containing temporal expressions or a pre-extracted TemporalAnchor.
        reference_time: Reference datetime for relative expressions (e.g., session/conversation time).
        half_life_days: Exponential decay half-life in days for dates outside target window.
        neutral_score: Score to return when query has no temporal anchor or memory source_timestamp is missing/invalid.

    Returns:
        Deterministic score in range [0.0, 1.0].
    """
    # 1. Resolve memory source timestamp
    mem_dt: datetime | None = None
    if isinstance(fact_or_timestamp, MemoryFact):
        raw_ts = fact_or_timestamp.metadata.get("source_timestamp")
        mem_dt = parse_datetime_str(raw_ts)
    elif isinstance(fact_or_timestamp, (str, datetime)):
        mem_dt = parse_datetime_str(fact_or_timestamp)

    if mem_dt is None:
        return neutral_score

    # 2. Resolve query temporal anchor
    anchor: TemporalAnchor | None = None
    if isinstance(query_or_anchor, TemporalAnchor):
        anchor = query_or_anchor
    elif isinstance(query_or_anchor, str):
        anchor = extract_temporal_anchor(query_or_anchor, reference_time=reference_time)

    if anchor is None:
        return neutral_score

    # 3. Compute score based on distance to anchor range
    mem_dt = normalize_datetime(mem_dt)
    start_dt = normalize_datetime(anchor.start_dt)
    end_dt = normalize_datetime(anchor.end_dt)

    if start_dt <= mem_dt <= end_dt:
        return 1.0

    if mem_dt < start_dt:
        distance_seconds = (start_dt - mem_dt).total_seconds()
    else:
        distance_seconds = (mem_dt - end_dt).total_seconds()

    distance_days = distance_seconds / 86400.0

    if half_life_days <= 0:
        return 0.0

    score = 2.0 ** (-distance_days / half_life_days)
    return max(0.0, min(1.0, float(score)))
