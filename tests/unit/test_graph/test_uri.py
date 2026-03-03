# tests/unit/test_graph/test_uri.py
"""
Unit tests for entity URI builder and parser.

Covers validation checklist items:
    V-VIII-16: build_entity_uri() produces valid URIs for all entity types.
    V-VIII-17: parse_entity_uri() roundtrips with build_entity_uri().
    V-VIII-18: parse_entity_uri() raises ValueError for malformed URIs.
"""

import pytest

from semantiscan.graph.uri import (
    VALID_DOMAINS,
    ParsedEntityURI,
    build_entity_uri,
    entity_uri_from_natural_key,
    parse_entity_uri,
)

# =========================================================================
# V-VIII-16: build_entity_uri produces valid URIs for all entity types
# =========================================================================


class TestBuildEntityURI:
    """Tests for build_entity_uri()."""

    def test_function_entity(self):
        uri = build_entity_uri("function", "myrepo/src/auth.py/login")
        assert uri == "memory://code/function/myrepo/src/auth.py/login"

    def test_class_entity(self):
        uri = build_entity_uri("class", "myrepo/src/models.py/User")
        assert uri == "memory://code/class/myrepo/src/models.py/User"

    def test_file_entity(self):
        uri = build_entity_uri("file", "myrepo/src/auth.py")
        assert uri == "memory://code/file/myrepo/src/auth.py"

    def test_module_entity(self):
        uri = build_entity_uri("module", "myrepo/src")
        assert uri == "memory://code/module/myrepo/src"

    def test_concept_entity(self):
        uri = build_entity_uri("concept", "authentication")
        assert uri == "memory://knowledge/concept/authentication"

    def test_memory_item_entity(self):
        uri = build_entity_uri("memory_item", "item_abc123")
        assert uri == "memory://memory/memory_item/item_abc123"

    def test_episodic_entity(self):
        uri = build_entity_uri("episodic", "conv_abc/turn_5")
        assert uri == "memory://memory/episodic/conv_abc/turn_5"

    def test_community_entity(self):
        uri = build_entity_uri("community", "cluster_42")
        assert uri == "memory://system/community/cluster_42"

    def test_repo_entity(self):
        uri = build_entity_uri("repo", "myrepo")
        assert uri == "memory://code/repo/myrepo"

    def test_commit_entity(self):
        uri = build_entity_uri("commit", "abc123def")
        assert uri == "memory://code/commit/abc123def"

    def test_conversation_entity(self):
        uri = build_entity_uri("conversation", "conv_xyz")
        assert uri == "memory://knowledge/conversation/conv_xyz"

    def test_unknown_type_defaults_to_code(self):
        uri = build_entity_uri("widget", "foo/bar")
        assert uri == "memory://code/widget/foo/bar"

    def test_explicit_domain_override(self):
        uri = build_entity_uri("custom_type", "foo", domain="system")
        assert uri == "memory://system/custom_type/foo"

    def test_strips_leading_trailing_slashes(self):
        uri = build_entity_uri("file", "/myrepo/auth.py/")
        assert uri == "memory://code/file/myrepo/auth.py"

    def test_empty_entity_type_raises(self):
        with pytest.raises(ValueError, match="entity_type must not be empty"):
            build_entity_uri("", "foo")

    def test_empty_identifier_raises(self):
        with pytest.raises(ValueError, match="identifier must not be empty"):
            build_entity_uri("function", "")

    def test_invalid_domain_raises(self):
        with pytest.raises(ValueError, match="Invalid domain"):
            build_entity_uri("function", "foo", domain="invalid")

    def test_whitespace_in_type_raises(self):
        with pytest.raises(ValueError, match="invalid characters"):
            build_entity_uri("func tion", "foo")

    def test_whitespace_in_identifier_raises(self):
        with pytest.raises(ValueError, match="invalid characters"):
            build_entity_uri("function", "foo bar")


# =========================================================================
# V-VIII-17: parse_entity_uri roundtrips with build_entity_uri
# =========================================================================


class TestParseEntityURI:
    """Tests for parse_entity_uri()."""

    def test_parse_code_function(self):
        result = parse_entity_uri("memory://code/function/myrepo/src/auth.py/login")
        assert result.domain == "code"
        assert result.entity_type == "function"
        assert result.identifier == "myrepo/src/auth.py/login"

    def test_parse_knowledge_concept(self):
        result = parse_entity_uri("memory://knowledge/concept/authentication")
        assert result.domain == "knowledge"
        assert result.entity_type == "concept"
        assert result.identifier == "authentication"

    def test_parse_memory_item(self):
        result = parse_entity_uri("memory://memory/memory_item/item_abc123")
        assert result.domain == "memory"
        assert result.entity_type == "memory_item"
        assert result.identifier == "item_abc123"

    def test_parse_system_community(self):
        result = parse_entity_uri("memory://system/community/cluster_42")
        assert result.domain == "system"
        assert result.entity_type == "community"
        assert result.identifier == "cluster_42"

    def test_preserves_raw_uri(self):
        uri = "memory://code/file/myrepo/src/auth.py"
        result = parse_entity_uri(uri)
        assert result.raw_uri == uri

    def test_returns_parsed_entity_uri(self):
        result = parse_entity_uri("memory://code/function/foo")
        assert isinstance(result, ParsedEntityURI)


class TestRoundTrip:
    """V-VIII-17: parse(build(...)) roundtrips correctly."""

    @pytest.mark.parametrize(
        "entity_type,identifier",
        [
            ("function", "myrepo/src/auth.py/login"),
            ("class", "myrepo/models.py/User"),
            ("concept", "authentication"),
            ("community", "cluster_42"),
            ("memory_item", "item_abc123"),
            ("file", "repo/path/to/file.py"),
        ],
    )
    def test_roundtrip(self, entity_type, identifier):
        uri = build_entity_uri(entity_type, identifier)
        parsed = parse_entity_uri(uri)
        assert parsed.entity_type == entity_type
        assert parsed.identifier == identifier


# =========================================================================
# V-VIII-18: parse_entity_uri raises ValueError for malformed URIs
# =========================================================================


class TestMalformedURIs:
    """V-VIII-18: Malformed URIs produce clear ValueError."""

    def test_wrong_scheme(self):
        with pytest.raises(ValueError, match="must start with 'memory://'"):
            parse_entity_uri("https://example.com/code/function/foo")

    def test_no_scheme(self):
        with pytest.raises(ValueError, match="must start with 'memory://'"):
            parse_entity_uri("code/function/foo")

    def test_missing_identifier(self):
        with pytest.raises(ValueError, match="must have format"):
            parse_entity_uri("memory://code/function")

    def test_missing_type_and_identifier(self):
        with pytest.raises(ValueError, match="must have format"):
            parse_entity_uri("memory://code")

    def test_empty_after_scheme(self):
        with pytest.raises(ValueError, match="must have format"):
            parse_entity_uri("memory://")

    def test_invalid_domain(self):
        with pytest.raises(ValueError, match="Invalid domain"):
            parse_entity_uri("memory://bogus/function/foo")

    def test_non_string(self):
        with pytest.raises(ValueError, match="must be a string"):
            parse_entity_uri(42)  # type: ignore[arg-type]

    def test_empty_string(self):
        with pytest.raises(ValueError, match="must start with"):
            parse_entity_uri("")


# =========================================================================
# Convenience helper
# =========================================================================


class TestEntityURIFromNaturalKey:
    """Test the convenience wrapper."""

    def test_basic(self):
        uri = entity_uri_from_natural_key("repo:myrepo/file:auth.py/fn:login", "function")
        assert uri.startswith("memory://code/function/")
        assert "repo:myrepo/file:auth.py/fn:login" in uri


class TestValidDomains:
    """Verify domain constants."""

    def test_all_expected_domains(self):
        assert VALID_DOMAINS == {"code", "knowledge", "memory", "system"}
