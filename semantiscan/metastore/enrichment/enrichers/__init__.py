# semantiscan/metastore/enrichment/enrichers/__init__.py
"""
Built-in enrichers for the enrichment framework (§71).

Available enrichers:
    - ``ParserEnricher``: Extract structural metadata via code analysis (§71.2).

Future (post-v1.0):
    - ``GitAnnotatorEnricher``: Git metadata extraction (§71.3).
    - ``LLMSummarizerEnricher``: LLM-based summarization (§71.4).
    - ``PolicyCheckerEnricher``: Policy/classification (§71.5).
    - ``SASTScannerEnricher``: Static analysis (§71.6).
"""

from .parser import ParserEnricher

__all__ = ["ParserEnricher"]
