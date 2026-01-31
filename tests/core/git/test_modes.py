# tests/core/git/test_modes.py
"""Tests for IngestionMode enum and related functions."""

import pytest

from semantiscan.core.git.modes import (
    DEFAULT_INGESTION_MODE,
    IngestionMode,
    validate_mode_for_operation,
)


class TestIngestionMode:
    """Tests for the IngestionMode enum."""

    def test_mode_values(self):
        """Test that all modes have expected string values."""
        assert IngestionMode.SNAPSHOT.value == "snapshot"
        assert IngestionMode.INCREMENTAL.value == "incremental"
        assert IngestionMode.HISTORICAL.value == "historical"
        assert IngestionMode.HISTORICAL_DELTA.value == "historical_delta"

    def test_tracks_history_property(self):
        """Test tracks_history property for each mode."""
        assert IngestionMode.SNAPSHOT.tracks_history is False
        assert IngestionMode.INCREMENTAL.tracks_history is False
        assert IngestionMode.HISTORICAL.tracks_history is True
        assert IngestionMode.HISTORICAL_DELTA.tracks_history is True

    def test_requires_state_property(self):
        """Test requires_state property for each mode."""
        assert IngestionMode.SNAPSHOT.requires_state is False
        assert IngestionMode.INCREMENTAL.requires_state is True
        assert IngestionMode.HISTORICAL.requires_state is False
        assert IngestionMode.HISTORICAL_DELTA.requires_state is False

    def test_is_delta_based_property(self):
        """Test is_delta_based property for each mode."""
        assert IngestionMode.SNAPSHOT.is_delta_based is False
        assert IngestionMode.INCREMENTAL.is_delta_based is True
        assert IngestionMode.HISTORICAL.is_delta_based is False
        assert IngestionMode.HISTORICAL_DELTA.is_delta_based is True

    def test_from_string_valid(self):
        """Test from_string with valid mode strings."""
        assert IngestionMode.from_string("snapshot") == IngestionMode.SNAPSHOT
        assert IngestionMode.from_string("SNAPSHOT") == IngestionMode.SNAPSHOT
        assert IngestionMode.from_string("incremental") == IngestionMode.INCREMENTAL
        assert IngestionMode.from_string("historical") == IngestionMode.HISTORICAL
        assert IngestionMode.from_string("historical_delta") == IngestionMode.HISTORICAL_DELTA

    def test_from_string_invalid(self):
        """Test from_string with invalid mode string."""
        with pytest.raises(ValueError) as exc_info:
            IngestionMode.from_string("invalid_mode")
        assert "Unknown ingestion mode" in str(exc_info.value)

    def test_get_default(self):
        """Test get_default returns SNAPSHOT."""
        assert IngestionMode.get_default() == IngestionMode.SNAPSHOT

    def test_default_constant(self):
        """Test DEFAULT_INGESTION_MODE constant."""
        assert DEFAULT_INGESTION_MODE == IngestionMode.SNAPSHOT

    def test_describe_returns_string(self):
        """Test describe returns non-empty string for all modes."""
        for mode in IngestionMode:
            description = mode.describe()
            assert isinstance(description, str)
            assert len(description) > 0


class TestValidateModeForOperation:
    """Tests for validate_mode_for_operation function."""

    def test_snapshot_always_valid(self):
        """Test SNAPSHOT mode is always valid."""
        is_valid, error = validate_mode_for_operation(
            IngestionMode.SNAPSHOT,
            has_state_file=False,
        )
        assert is_valid is True
        assert error is None

    def test_incremental_requires_state(self):
        """Test INCREMENTAL requires state file."""
        is_valid, error = validate_mode_for_operation(
            IngestionMode.INCREMENTAL,
            has_state_file=False,
        )
        assert is_valid is False
        assert "state file" in error.lower()

        # With state file
        is_valid, error = validate_mode_for_operation(
            IngestionMode.INCREMENTAL,
            has_state_file=True,
        )
        assert is_valid is True
        assert error is None

    def test_historical_requires_end_ref(self):
        """Test HISTORICAL requires end_ref."""
        is_valid, error = validate_mode_for_operation(
            IngestionMode.HISTORICAL,
            end_ref=None,
        )
        assert is_valid is False
        assert "end_ref" in error.lower()

        # With end_ref
        is_valid, error = validate_mode_for_operation(
            IngestionMode.HISTORICAL,
            end_ref="HEAD",
        )
        assert is_valid is True
        assert error is None

    def test_historical_delta_requires_end_ref(self):
        """Test HISTORICAL_DELTA requires end_ref."""
        is_valid, error = validate_mode_for_operation(
            IngestionMode.HISTORICAL_DELTA,
            end_ref=None,
        )
        assert is_valid is False

        is_valid, error = validate_mode_for_operation(
            IngestionMode.HISTORICAL_DELTA,
            end_ref="v1.0",
        )
        assert is_valid is True
