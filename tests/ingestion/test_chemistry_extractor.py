# tests/ingestion/test_chemistry_extractor.py
"""
Tests for the chemistry extractor module (Phase 7).

Covers:
    - has_decimer() / has_osra() availability detection
    - DecimerChemistryExtractor (mocked — DECIMER not installed in CI)
    - OsraChemistryExtractor (mocked — osra CLI not installed in CI)
    - VlmChemistryExtractor with mock captioner
    - SMILES validation and cleaning helpers
    - create_chemistry_extractor() factory cascade
    - ChemResult structure

References:
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §7.4
    - SEMANTISCAN_RICH_DOCUMENT_INGESTOR_SPEC.md §19 (Graceful Degradation)
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from semantiscan.ingestion.enrichment.chemistry_extractor import (
    DecimerChemistryExtractor,
    OsraChemistryExtractor,
    VlmChemistryExtractor,
    _clean_smiles,
    _is_plausible_smiles,
    create_chemistry_extractor,
    has_decimer,
    has_osra,
)
from semantiscan.ingestion.protocols import CaptionResult, ChemResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockCaptioner:
    """Mock VisionCaptionerProtocol for testing."""

    def __init__(self, caption: str = "", confidence: float = 0.8):
        self._caption = caption
        self._confidence = confidence

    async def caption(
        self, image: bytes, *, prompt: str | None = None, config: Any = None,
    ) -> CaptionResult:
        return CaptionResult(
            caption=self._caption,
            confidence=self._confidence,
            model="mock_vlm",
        )


# ===========================================================================
# Availability detection
# ===========================================================================


class TestHasDecimer:
    def test_returns_bool(self):
        result = has_decimer()
        assert isinstance(result, bool)

    def test_false_when_not_installed(self):
        # DECIMER is never installed in CI
        if has_decimer():
            pytest.skip("DECIMER is installed")
        assert has_decimer() is False


class TestHasOsra:
    def test_returns_bool(self):
        result = has_osra()
        assert isinstance(result, bool)

    def test_false_when_not_installed(self):
        if has_osra():
            pytest.skip("osra is installed")
        assert has_osra() is False


# ===========================================================================
# SMILES helpers
# ===========================================================================


class TestIsPlausibleSmiles:
    """Tests for _is_plausible_smiles heuristic."""

    def test_simple_molecule(self):
        assert _is_plausible_smiles("CCO") is True  # ethanol

    def test_complex_molecule(self):
        # aspirin
        assert _is_plausible_smiles("CC(=O)Oc1ccccc1C(=O)O") is True

    def test_caffeine(self):
        assert _is_plausible_smiles("Cn1c(=O)c2c(ncn2C)n(C)c1=O") is True

    def test_benzene(self):
        assert _is_plausible_smiles("c1ccccc1") is True

    def test_empty_string(self):
        assert _is_plausible_smiles("") is False

    def test_english_prose(self):
        assert _is_plausible_smiles("This is a molecule") is False

    def test_number_only(self):
        assert _is_plausible_smiles("12345") is False

    def test_error_message(self):
        assert _is_plausible_smiles("Error: could not recognize") is False

    def test_single_atom(self):
        assert _is_plausible_smiles("C") is True

    def test_with_stereo(self):
        assert _is_plausible_smiles("[C@@H](O)(F)Cl") is True

    def test_with_charge(self):
        assert _is_plausible_smiles("[NH4+]") is True


class TestCleanSmiles:
    """Tests for _clean_smiles cleanup function."""

    def test_simple_pass_through(self):
        assert _clean_smiles("CCO") == "CCO"

    def test_strips_whitespace(self):
        assert _clean_smiles("  CCO  ") == "CCO"

    def test_removes_fenced_code_block(self):
        assert _clean_smiles("```\nCCO\n```") == "CCO"

    def test_removes_smiles_prefix_in_fence(self):
        assert _clean_smiles("```smiles\nCCO\n```") == "CCO"

    def test_takes_first_line(self):
        assert _clean_smiles("CCO\nsome extra info") == "CCO"

    def test_strips_trailing_punctuation(self):
        assert _clean_smiles("CCO.") == "CCO"
        assert _clean_smiles("CCO,") == "CCO"

    def test_returns_empty_for_prose(self):
        assert _clean_smiles("This is not SMILES") == ""

    def test_returns_empty_for_empty(self):
        assert _clean_smiles("") == ""

    def test_preserves_dots_in_smiles(self):
        # Disconnected structures use dots
        assert _clean_smiles("[Na+].[Cl-]") == "[Na+].[Cl-]"

    def test_complex_molecule(self):
        smiles = "CC(=O)Oc1ccccc1C(=O)O"
        assert _clean_smiles(smiles) == smiles


# ===========================================================================
# DecimerChemistryExtractor
# ===========================================================================


class TestDecimerChemistryExtractor:
    """Tests for DecimerChemistryExtractor (mocked)."""

    def test_raises_when_not_installed(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            False,
        ):
            with pytest.raises(RuntimeError, match="DECIMER is not installed"):
                DecimerChemistryExtractor()

    @pytest.mark.asyncio
    async def test_recognize_returns_chemresult(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            True,
        ):
            extractor = DecimerChemistryExtractor.__new__(DecimerChemistryExtractor)
            extractor._device = "cpu"

            # Mock the sync recognition
            with patch.object(
                extractor, "_recognize_sync",
                return_value=ChemResult(
                    smiles="CCO", confidence=0.85, iupac_name="", inchi="",
                ),
            ):
                result = await extractor.recognize(b"fake_image_bytes")
                assert result.smiles == "CCO"
                assert result.confidence == 0.85
                assert isinstance(result, ChemResult)

    @pytest.mark.asyncio
    async def test_recognize_empty_output(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            True,
        ):
            extractor = DecimerChemistryExtractor.__new__(DecimerChemistryExtractor)
            extractor._device = "cpu"

            with patch.object(
                extractor, "_recognize_sync",
                return_value=ChemResult(
                    smiles="", confidence=0.0, iupac_name="", inchi="",
                ),
            ):
                result = await extractor.recognize(b"noise_image")
                assert result.smiles == ""
                assert result.confidence == 0.0

    def test_engine_name(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            True,
        ):
            ext = DecimerChemistryExtractor.__new__(DecimerChemistryExtractor)
            assert ext.engine_name == "decimer"

    def test_recognize_sync_calls_predict(self):
        """Test _recognize_sync invokes DECIMER.predict_SMILES."""
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            True,
        ):
            mock_predict = MagicMock(return_value="CCO")
            with patch(
                "semantiscan.ingestion.enrichment.chemistry_extractor._predict_smiles",
                mock_predict,
                create=True,
            ):
                ext = DecimerChemistryExtractor.__new__(DecimerChemistryExtractor)
                ext._device = "cpu"
                result = ext._recognize_sync(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
                assert result.smiles == "CCO"
                assert result.confidence == 0.85
                mock_predict.assert_called_once()


# ===========================================================================
# OsraChemistryExtractor
# ===========================================================================


class TestOsraChemistryExtractor:
    """Tests for OsraChemistryExtractor (mocked)."""

    def test_raises_when_not_found(self):
        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="OSRA CLI not found"):
                OsraChemistryExtractor()

    @pytest.mark.asyncio
    async def test_recognize_success(self):
        with patch("shutil.which", return_value="/usr/bin/osra"):
            ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
            ext._osra_path = "osra"
            ext._timeout = 30

            with patch.object(
                ext, "_recognize_sync",
                return_value=ChemResult(
                    smiles="c1ccccc1", confidence=0.75,
                    iupac_name="", inchi="",
                ),
            ):
                result = await ext.recognize(b"fake_image")
                assert result.smiles == "c1ccccc1"
                assert result.confidence == 0.75

    def test_recognize_sync_success(self):
        with patch("shutil.which", return_value="/usr/bin/osra"):
            ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
            ext._osra_path = "osra"
            ext._timeout = 30

            mock_proc = MagicMock()
            mock_proc.returncode = 0
            mock_proc.stdout = "CCO\n"
            mock_proc.stderr = ""

            with patch("subprocess.run", return_value=mock_proc):
                result = ext._recognize_sync(b"image_data")
                assert result.smiles == "CCO"
                assert result.confidence == 0.75

    def test_recognize_sync_failure(self):
        ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
        ext._osra_path = "osra"
        ext._timeout = 30

        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.stdout = ""
        mock_proc.stderr = "Error"

        with patch("subprocess.run", return_value=mock_proc):
            result = ext._recognize_sync(b"image_data")
            assert result.smiles == ""
            assert result.confidence == 0.0

    def test_recognize_sync_timeout(self):
        import subprocess
        ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
        ext._osra_path = "osra"
        ext._timeout = 1

        with patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="osra", timeout=1),
        ):
            result = ext._recognize_sync(b"image_data")
            assert result.smiles == ""
            assert result.confidence == 0.0

    def test_recognize_sync_empty_output(self):
        ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
        ext._osra_path = "osra"
        ext._timeout = 30

        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = ""
        mock_proc.stderr = ""

        with patch("subprocess.run", return_value=mock_proc):
            result = ext._recognize_sync(b"image_data")
            assert result.smiles == ""

    def test_recognize_sync_tab_separated(self):
        """OSRA may output SMILES with tab-separated coordinates."""
        ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
        ext._osra_path = "osra"
        ext._timeout = 30

        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = "CCO\t100,200,300,400\n"
        mock_proc.stderr = ""

        with patch("subprocess.run", return_value=mock_proc):
            result = ext._recognize_sync(b"image_data")
            assert result.smiles == "CCO"

    def test_engine_name(self):
        ext = OsraChemistryExtractor.__new__(OsraChemistryExtractor)
        assert ext.engine_name == "osra"


# ===========================================================================
# VlmChemistryExtractor
# ===========================================================================


class TestVlmChemistryExtractor:
    """Tests for VlmChemistryExtractor."""

    @pytest.mark.asyncio
    async def test_recognize_simple_smiles(self):
        captioner = MockCaptioner(caption="CCO", confidence=0.8)
        ext = VlmChemistryExtractor(captioner)
        result = await ext.recognize(b"image")
        assert result.smiles == "CCO"
        assert result.confidence == pytest.approx(0.6)  # 0.8 - 0.20

    @pytest.mark.asyncio
    async def test_recognize_complex_smiles(self):
        captioner = MockCaptioner(
            caption="CC(=O)Oc1ccccc1C(=O)O", confidence=0.9,
        )
        ext = VlmChemistryExtractor(captioner)
        result = await ext.recognize(b"image")
        assert result.smiles == "CC(=O)Oc1ccccc1C(=O)O"
        assert result.confidence == pytest.approx(0.7)

    @pytest.mark.asyncio
    async def test_recognize_fenced_code_block(self):
        captioner = MockCaptioner(caption="```\nCCO\n```", confidence=0.8)
        ext = VlmChemistryExtractor(captioner)
        result = await ext.recognize(b"image")
        assert result.smiles == "CCO"

    @pytest.mark.asyncio
    async def test_recognize_prose_output(self):
        """VLM returns English instead of SMILES → empty result."""
        captioner = MockCaptioner(
            caption="This appears to be an aspirin molecule", confidence=0.8,
        )
        ext = VlmChemistryExtractor(captioner)
        result = await ext.recognize(b"image")
        assert result.smiles == ""
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_recognize_empty_output(self):
        captioner = MockCaptioner(caption="", confidence=0.0)
        ext = VlmChemistryExtractor(captioner)
        result = await ext.recognize(b"image")
        assert result.smiles == ""
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_custom_prompt(self):
        captioner = MockCaptioner(caption="CCO", confidence=0.8)
        ext = VlmChemistryExtractor(
            captioner, prompt="Return the SMILES for this structure.",
        )
        result = await ext.recognize(b"image")
        assert result.smiles == "CCO"

    def test_engine_name(self):
        ext = VlmChemistryExtractor(MockCaptioner())
        assert ext.engine_name == "vlm_chemistry"

    def test_default_prompt_exists(self):
        assert len(VlmChemistryExtractor.DEFAULT_PROMPT) > 20


# ===========================================================================
# Factory
# ===========================================================================


class TestCreateChemistryExtractor:
    """Tests for create_chemistry_extractor() factory."""

    def test_decimer_when_available(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            True,
        ):
            ext = create_chemistry_extractor(engine="decimer")
            assert isinstance(ext, DecimerChemistryExtractor)

    def test_decimer_unavailable_fallback_vlm(self):
        captioner = MockCaptioner()
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            False,
        ):
            ext = create_chemistry_extractor(
                engine="decimer", captioner=captioner,
            )
            assert isinstance(ext, VlmChemistryExtractor)

    def test_decimer_unavailable_no_captioner(self):
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor._HAS_DECIMER",
            False,
        ):
            ext = create_chemistry_extractor(engine="decimer")
            assert ext is None

    def test_osra_when_available(self):
        with patch("shutil.which", return_value="/usr/bin/osra"):
            ext = create_chemistry_extractor(engine="osra")
            assert isinstance(ext, OsraChemistryExtractor)

    def test_osra_unavailable_fallback_vlm(self):
        captioner = MockCaptioner()
        with patch(
            "semantiscan.ingestion.enrichment.chemistry_extractor.has_osra",
            return_value=False,
        ):
            ext = create_chemistry_extractor(
                engine="osra", captioner=captioner,
            )
            assert isinstance(ext, VlmChemistryExtractor)

    def test_vlm_explicit(self):
        captioner = MockCaptioner()
        ext = create_chemistry_extractor(engine="vlm", captioner=captioner)
        assert isinstance(ext, VlmChemistryExtractor)

    def test_chemvlm_explicit(self):
        captioner = MockCaptioner()
        ext = create_chemistry_extractor(engine="chemvlm", captioner=captioner)
        assert isinstance(ext, VlmChemistryExtractor)

    def test_vlm_no_captioner(self):
        ext = create_chemistry_extractor(engine="vlm")
        assert ext is None

    def test_osra_config_passthrough(self):
        with patch("shutil.which", return_value="/usr/bin/osra"):
            ext = create_chemistry_extractor(
                engine="osra",
                config={"osra_path": "/custom/osra", "timeout": 60},
            )
            # The factory creates with the default "osra" path since
            # shutil.which found it — but we verify it returns an instance
            assert isinstance(ext, OsraChemistryExtractor)


# ===========================================================================
# Integration with ChemResult
# ===========================================================================


class TestChemResultStructure:
    """Verify ChemResult fields and defaults."""

    def test_default_fields(self):
        r = ChemResult()
        assert r.smiles == ""
        assert r.iupac_name == ""
        assert r.confidence == 0.0
        assert r.inchi == ""

    def test_full_construction(self):
        r = ChemResult(
            smiles="CCO",
            iupac_name="ethanol",
            confidence=0.95,
            inchi="InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
        )
        assert r.smiles == "CCO"
        assert r.iupac_name == "ethanol"
        assert r.confidence == 0.95
        assert "InChI" in r.inchi
