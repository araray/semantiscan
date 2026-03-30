# semantiscan/ingestion/extractors/__init__.py
"""
Format-specific document extractors.

Each extractor implements
:class:`~semantiscan.ingestion.protocols.DocumentExtractorProtocol`
and produces a :class:`~semantiscan.ingestion.models.DocumentIR`.

Available extractors:

- :class:`HtmlExtractor` — BeautifulSoup-based HTML/XHTML extraction.
- :class:`PdfExtractor` — PyMuPDF dual-track PDF extraction.
- :class:`EpubExtractor` — ebooklib OPF/spine-based EPUB extraction.
- :class:`DjvuExtractor` — DJVU extraction with graceful degradation.

.. versionadded:: 0.40.0
"""

from semantiscan.ingestion.extractors.djvu_extractor import DjvuExtractor
from semantiscan.ingestion.extractors.epub_extractor import EpubExtractor
from semantiscan.ingestion.extractors.html_extractor import HtmlExtractor
from semantiscan.ingestion.extractors.pdf_extractor import PdfExtractor

__all__ = [
    "HtmlExtractor",
    "PdfExtractor",
    "EpubExtractor",
    "DjvuExtractor",
]
