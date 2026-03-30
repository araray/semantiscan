# tests/ingestion/test_config_and_events.py
"""
Unit tests for the document configuration schema (§16) and
rich document ingestion event types (§18).

Verifies that:
    1. The ``document`` section exists in DEFAULT_CONFIG.
    2. All sub-sections have the expected keys and default values.
    3. All new EventType members exist and have correct string values.

Test target: ~20 tests.
"""

from __future__ import annotations

import pytest

from semantiscan.config.loader import DEFAULT_CONFIG
from semantiscan.events import EventType


# =============================================================================
# DOCUMENT CONFIG SCHEMA TESTS
# =============================================================================


class TestDocumentConfigPresent:
    """Verify the document config section exists and has correct structure."""

    def test_document_section_exists(self):
        assert "document" in DEFAULT_CONFIG

    def test_document_enabled_default(self):
        assert DEFAULT_CONFIG["document"]["enabled"] is True

    def test_blob_store_defaults(self):
        doc = DEFAULT_CONFIG["document"]
        assert doc["blob_store"] == "local"
        assert "blobs" in doc["blob_store_path"]


class TestDocumentOcrConfig:
    def test_ocr_section_exists(self):
        ocr = DEFAULT_CONFIG["document"]["ocr"]
        assert ocr["enabled"] is True
        assert ocr["engine"] == "tesseract"

    def test_ocr_defaults(self):
        ocr = DEFAULT_CONFIG["document"]["ocr"]
        assert ocr["min_text_density"] == 50
        assert ocr["confidence_threshold"] == 0.3
        assert "eng" in ocr["tesseract_languages"]
        assert ocr["fallback_engine"] == ""


class TestDocumentVlmConfig:
    def test_vlm_disabled_by_default(self):
        assert DEFAULT_CONFIG["document"]["vlm"]["enabled"] is False

    def test_vlm_defaults(self):
        vlm = DEFAULT_CONFIG["document"]["vlm"]
        assert vlm["provider"] == "llmcore"
        assert vlm["device"] == "cpu"


class TestDocumentEnrichmentSubsections:
    """Verify all optional enrichment sub-sections exist with correct defaults."""

    @pytest.mark.parametrize("section,default_enabled", [
        ("formulas", False),
        ("tables", False),
        ("charts", False),
        ("chemistry", False),
        ("vision", False),
        ("language", True),
    ])
    def test_enrichment_section_exists(self, section: str, default_enabled: bool):
        sub = DEFAULT_CONFIG["document"][section]
        assert sub["enabled"] is default_enabled

    def test_formulas_engine_default(self):
        assert DEFAULT_CONFIG["document"]["formulas"]["engine"] == "pix2tex"

    def test_tables_engine_default(self):
        assert DEFAULT_CONFIG["document"]["tables"]["engine"] == "pdfplumber"

    def test_language_model_default(self):
        assert DEFAULT_CONFIG["document"]["language"]["model"] == "fasttext"


class TestDocumentChunkingConfig:
    def test_chunking_section_exists(self):
        ch = DEFAULT_CONFIG["document"]["chunking"]
        assert ch["strategy"] == "auto"
        assert ch["max_chunk_tokens"] == 1000
        assert ch["min_chunk_tokens"] == 50
        assert ch["overlap_tokens"] == 50

    def test_preservation_defaults(self):
        ch = DEFAULT_CONFIG["document"]["chunking"]
        assert ch["preserve_equations"] is True
        assert ch["preserve_tables"] is True
        assert ch["preserve_stanzas"] is True


class TestDocumentWebEnrichmentConfig:
    def test_kill_switch_default(self):
        enr = DEFAULT_CONFIG["document"]["enrichment"]
        assert enr["allow_internet_access"] is False

    def test_rate_limit_default(self):
        enr = DEFAULT_CONFIG["document"]["enrichment"]
        assert enr["max_requests_per_minute"] == 10
        assert enr["cache_ttl_hours"] == 720

    @pytest.mark.parametrize("provider,expected_enabled", [
        ("crossref", True),
        ("openalex", True),
        ("openlibrary", True),
        ("arxiv", True),
        ("ncbi", False),
        ("wikidata", False),
        ("orcid", False),
        ("ror", False),
    ])
    def test_provider_defaults(self, provider: str, expected_enabled: bool):
        prov = DEFAULT_CONFIG["document"]["enrichment"][provider]
        assert prov["enabled"] is expected_enabled


class TestDocumentImageEmbeddingsConfig:
    def test_disabled_by_default(self):
        ie = DEFAULT_CONFIG["document"]["image_embeddings"]
        assert ie["enabled"] is False
        assert ie["model"] == "clip-vit-l-14"
        assert ie["collection_suffix"] == "_images"


class TestDocumentFormatSpecificConfig:
    def test_pdf_section(self):
        pdf = DEFAULT_CONFIG["document"]["pdf"]
        assert pdf["layout_engine"] == "pymupdf"
        assert pdf["extract_outline"] is True
        assert pdf["suppress_headers_footers"] is True
        assert pdf["multicolumn_detection"] is True

    def test_djvu_section(self):
        djvu = DEFAULT_CONFIG["document"]["djvu"]
        assert djvu["prefer_text_layer"] is True
        assert djvu["rasterization_dpi"] == 300

    def test_html_section(self):
        html = DEFAULT_CONFIG["document"]["html"]
        assert html["fetch_remote_images"] is False
        assert html["strip_scripts"] is True


# =============================================================================
# EVENT TYPE TESTS
# =============================================================================


class TestDocumentEventTypes:
    """Verify all rich document ingestion event types exist."""

    @pytest.mark.parametrize("event_name,event_value", [
        ("DOCUMENT_IDENTIFY_STARTED", "document_identify_started"),
        ("DOCUMENT_IDENTIFY_COMPLETED", "document_identify_completed"),
        ("DOCUMENT_EXTRACT_STARTED", "document_extract_started"),
        ("DOCUMENT_EXTRACT_COMPLETED", "document_extract_completed"),
        ("DOCUMENT_EXTRACT_FAILED", "document_extract_failed"),
        ("DOCUMENT_NORMALIZE_COMPLETED", "document_normalize_completed"),
        ("DOCUMENT_ENRICH_STARTED", "document_enrich_started"),
        ("DOCUMENT_ENRICH_COMPLETED", "document_enrich_completed"),
        ("DOCUMENT_CHUNK_COMPLETED", "document_chunk_completed"),
        ("DOCUMENT_CATALOG_COMPLETED", "document_catalog_completed"),
        ("DOCUMENT_INGESTED", "document_ingested"),
        ("CHUNK_INGESTED", "chunk_ingested"),
        ("ASSET_STORED", "asset_stored"),
        ("BLOB_STORED", "blob_stored"),
        ("BLOB_DEDUPLICATED", "blob_deduplicated"),
    ])
    def test_event_exists(self, event_name: str, event_value: str):
        evt = getattr(EventType, event_name)
        assert evt.value == event_value

    def test_event_types_are_str_enum(self):
        assert EventType.DOCUMENT_INGESTED == "document_ingested"
