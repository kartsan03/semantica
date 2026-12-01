"""Regression tests for UTC timestamp comparison in ConflictResolver most_recent."""

from datetime import datetime, timezone

from semantica.conflicts import (
    Conflict,
    ConflictDetector,
    ConflictResolver,
    ConflictType,
    resolve_conflicts,
)


def test_most_recent_compares_timezone_offsets_chronologically():
    """ISO strings with timezone offsets must compare chronologically, not lexically."""
    entities = [
        {
            "id": "emp-42",
            "source": "hr_eu",
            "salary": 100000,
            "metadata": {"timestamp": "2025-03-01T10:00:00+02:00"},  # 08:00 UTC
        },
        {
            "id": "emp-42",
            "source": "hr_us",
            "salary": 115000,
            "metadata": {"timestamp": "2025-03-01T09:00:00Z"},  # 09:00 UTC
        },
    ]
    detector = ConflictDetector()
    resolver = ConflictResolver()

    for ordered in (entities, list(reversed(entities))):
        conflict = detector.detect_value_conflicts(ordered, "salary")[0]
        result = resolver.resolve_conflict(conflict, strategy="most_recent")
        assert result.resolved is True
        assert result.resolved_value == 115000
        assert result.sources_used == ["hr_us"]


def test_most_recent_handles_mixed_iso_strings_and_datetimes():
    """Mixed ISO strings and naive/aware datetimes must compare without TypeError."""
    conflict = Conflict(
        conflict_id="c_mixed_ts",
        conflict_type=ConflictType.VALUE_CONFLICT,
        entity_id="ticker-acme",
        property_name="price",
        conflicting_values=[98.5, 102.0, 105.25],
        sources=[
            {
                "document": "feed_naive",
                "metadata": {"timestamp": datetime(2025, 1, 10)},
            },
            {
                "document": "feed_iso",
                "metadata": {"timestamp": "2025-02-15T12:00:00Z"},
            },
            {
                "document": "feed_aware",
                "metadata": {
                    "timestamp": datetime(2025, 3, 1, 8, 0, tzinfo=timezone.utc)
                },
            },
        ],
    )

    result = resolve_conflicts(conflict, method="most_recent")
    assert result.resolved is True
    assert result.resolved_value == 105.25
    assert result.sources_used == ["feed_aware"]
