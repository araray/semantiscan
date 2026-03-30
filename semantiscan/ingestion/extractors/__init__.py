# semantiscan/ingestion/extractors/__init__.py
"""
Format-specific document extractors.

Each extractor implements
:class:`~semantiscan.ingestion.protocols.DocumentExtractorProtocol`
and produces a :class:`~semantiscan.ingestion.models.DocumentIR`.

Available extractors:

- :class:`HtmlExtractor` — BeautifulSoup-based HTML/XHTML extraction.
- :class:`DjvuExtractor` — DJVU extraction with graceful degradation.
- ``PdfExtractor`` — (Phase 1B) PyMuPDF dual-track extraction.
- ``EpubExtractor`` — (Phase 1B) ebooklib OPF/spine-based extraction.

.. versionadded:: 0.40.0
"""

from semantiscan.ingestion.extractors.djvu_extractor import DjvuExtractor
from semantiscan.ingestion.extractors.html_extractor import HtmlExtractor

__all__ = [
    "HtmlExtractor",
    "DjvuExtractor",
]
