# semantiscan/metastore/enrichment/enrichers/parser.py
"""
Parser enricher — extract structural metadata via code analysis (§71.2).

On ``CHUNK_INGESTED`` events for code files:
    1. Parse the chunk content using the ``analysis/`` package
       (Python ``ast`` → tree-sitter → regex cascade).
    2. Extract symbols (functions, classes, methods).
    3. Create entities for each discovered symbol.
    4. Create ``DEFINES`` edges (chunk entity → symbol entity).
    5. Record structural facts (``code.language``, ``code.structure``,
       ``code.symbols_defined``, ``code.complexity``).
    6. Create ``IMPORTS`` edges for import relationships.

The enricher delegates to ``semantiscan.analysis.extract_structure``
for the actual parsing, ensuring consistent extraction across the
entire codebase.

Enricher protocol compliance:
    - ``name``:             ``"parser_treesitter"``
    - ``namespace``:        ``"parser"``
    - ``event_types``:      ``["CHUNK_INGESTED"]``
    - ``version``:          ``"1.0.0"``
    - ``inline_eligible``:  ``True`` (fast enough for inline use)

References:
    - Spec §71.2: Parser Enricher (tree-sitter)
    - Spec §107–113: Code Intelligence Architecture
    - Spec §70.2: EnricherProtocol
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import EnrichmentResult

logger = logging.getLogger(__name__)

# Languages supported by the analysis package's extract_structure cascade
_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {
        "python",
        "javascript",
        "typescript",
        "go",
        "rust",
        "java",
        "cpp",
        "c",
        "ruby",
        "php",
    }
)


class ParserEnricher:
    """Extract structural metadata from code chunks via code analysis.

    Uses the ``semantiscan.analysis`` package's three-tier extraction
    cascade (Python ``ast`` → tree-sitter → regex fallback) to parse
    chunk content and produce symbol entities, structural facts, and
    relationship edges.

    Attributes:
        name: ``"parser_treesitter"`` (spec-mandated name).
        namespace: ``"parser"`` (maps to MetaStore namespace priority).
        event_types: ``["CHUNK_INGESTED"]``.
        version: ``"1.0.0"``.
        inline_eligible: ``True`` — safe for inline enrichment during
            ingestion (parsing is fast, < 50ms per chunk).
    """

    name: str = "parser_treesitter"
    namespace: str = "parser"
    event_types: list[str] = ["CHUNK_INGESTED"]
    version: str = "1.0.0"
    inline_eligible: bool = True

    def __init__(self) -> None:
        self._pid_generator: Any = None  # Lazy-loaded

    async def initialize(self) -> None:
        """Load the PID generator (deferred to avoid import-time cost)."""
        from semantiscan.metastore.pid import PIDGenerator

        self._pid_generator = PIDGenerator()

    async def close(self) -> None:
        """No resources to release."""
        pass

    async def process(self, event_payload: dict[str, Any]) -> EnrichmentResult:
        """Process a ``CHUNK_INGESTED`` event (V-VI-14, V-VI-15).

        Args:
            event_payload: Event payload with keys:
                - ``chunk_id``: Vector store chunk ID.
                - ``chunk_entity_id``: MetaStore entity ID for the chunk
                  (optional; used as DEFINES edge source).
                - ``file_path``: Source file path.
                - ``language``: Programming language identifier.
                - ``content``: Chunk source code.
                - ``repo``: Repository identifier (optional).

        Returns:
            ``EnrichmentResult`` with symbol entities, structural facts,
            and DEFINES/IMPORTS edges.  Returns ``skipped=True`` for
            non-code chunks or unsupported languages (V-VI-15).
        """
        language = (event_payload.get("language") or "").lower()

        # Skip non-code chunks (V-VI-15)
        if language not in _SUPPORTED_LANGUAGES:
            return EnrichmentResult(skipped=True)

        content = event_payload.get("content", "")
        if not content or not content.strip():
            return EnrichmentResult(skipped=True)

        chunk_id = event_payload.get("chunk_id", "")
        chunk_entity_id = event_payload.get("chunk_entity_id", "")
        file_path = event_payload.get("file_path", "")
        repo = event_payload.get("repo", "")

        # Ensure PID generator is available
        if self._pid_generator is None:
            await self.initialize()

        result = EnrichmentResult()

        # --- Parse with the analysis package ---
        try:
            from semantiscan.analysis import extract_structure

            module = extract_structure(
                content,
                file_path=file_path,
                language=language,
            )
        except Exception as exc:
            logger.warning(
                "Parser enricher: extraction failed for %s (%s): %s",
                file_path,
                language,
                exc,
            )
            # Return chunk-level facts even if symbol extraction fails
            return self._chunk_level_facts(chunk_entity_id, language, file_path, content, result)

        # --- Record chunk-level structural facts ---
        result = self._chunk_level_facts(chunk_entity_id, language, file_path, content, result)

        # --- Create symbol entities + DEFINES edges (V-VI-14) ---
        for sym in module.symbols:
            fqn = self._build_fqn(file_path, sym.qualified_name, repo)
            pid = self._pid_generator.compute_symbol_pid(fqn)

            # Entity for the symbol
            entity_nk = fqn
            result.entities.append(
                {
                    "entity_type": sym.kind,  # function, class, method
                    "natural_key": entity_nk,
                    "pid": pid,
                }
            )

            # Structural facts on the symbol entity
            symbol_facts = [
                {
                    "entity_id": entity_nk,  # Resolved by manager
                    "key": "code.language",
                    "value": language,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": entity_nk,
                    "key": "code.structure",
                    "value": sym.kind,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": entity_nk,
                    "key": "code.file_path",
                    "value": file_path,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": entity_nk,
                    "key": "code.start_line",
                    "value": sym.start_line,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": entity_nk,
                    "key": "code.end_line",
                    "value": sym.end_line,
                    "namespace": self.namespace,
                },
            ]
            if sym.signature:
                symbol_facts.append(
                    {
                        "entity_id": entity_nk,
                        "key": "code.signature",
                        "value": sym.signature,
                        "namespace": self.namespace,
                    }
                )
            if sym.docstring:
                symbol_facts.append(
                    {
                        "entity_id": entity_nk,
                        "key": "code.docstring",
                        "value": sym.docstring,
                        "namespace": self.namespace,
                    }
                )
            result.facts.extend(symbol_facts)

            # DEFINES edge: chunk → symbol (V-VI-14)
            if chunk_entity_id:
                result.edges.append(
                    {
                        "src_entity_id": chunk_entity_id,
                        "rel_type": "DEFINES",
                        "dst_entity_id": entity_nk,  # Resolved by manager
                        "namespace": self.namespace,
                        "properties": {
                            "start_line": sym.start_line,
                            "end_line": sym.end_line,
                        },
                    }
                )

        # --- IMPORTS edges ---
        if module.imports and chunk_entity_id:
            for imp in module.imports:
                result.edges.append(
                    {
                        "src_entity_id": chunk_entity_id,
                        "rel_type": "IMPORTS",
                        "dst_entity_id": imp,  # May not resolve — that's OK
                        "namespace": self.namespace,
                    }
                )

        # --- Record symbol count on chunk ---
        if chunk_entity_id and module.symbols:
            result.facts.append(
                {
                    "entity_id": chunk_entity_id,
                    "key": "code.symbols_defined",
                    "value": [s.qualified_name for s in module.symbols],
                    "namespace": self.namespace,
                }
            )

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _chunk_level_facts(
        self,
        chunk_entity_id: str,
        language: str,
        file_path: str,
        content: str,
        result: EnrichmentResult,
    ) -> EnrichmentResult:
        """Add chunk-level structural facts to the result.

        These facts are always produced, even if symbol extraction
        fails (graceful degradation).
        """
        if not chunk_entity_id:
            return result

        result.facts.extend(
            [
                {
                    "entity_id": chunk_entity_id,
                    "key": "code.language",
                    "value": language,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": chunk_entity_id,
                    "key": "code.file_path",
                    "value": file_path,
                    "namespace": self.namespace,
                },
                {
                    "entity_id": chunk_entity_id,
                    "key": "code.line_count",
                    "value": content.count("\n") + 1,
                    "namespace": self.namespace,
                },
            ]
        )
        return result

    @staticmethod
    def _build_fqn(file_path: str, qualified_name: str, repo: str = "") -> str:
        """Build a fully qualified name for a symbol entity.

        Format: ``repo:<repo>/file:<path>/sym:<qualified_name>``
        or ``file:<path>/sym:<qualified_name>`` if no repo.

        Args:
            file_path: Source file path.
            qualified_name: Dot-separated symbol name.
            repo: Optional repository identifier.

        Returns:
            FQN string suitable for use as ``natural_key``.
        """
        parts = []
        if repo:
            parts.append(f"repo:{repo}")
        parts.append(f"file:{file_path}")
        parts.append(f"sym:{qualified_name}")
        return "/".join(parts)
