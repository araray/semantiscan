# semantiscan/metastore/pid.py
"""
Persistent Identifier (PID) System — Structural hashing for code entities.

PIDs provide stable identifiers for code entities that survive file renames,
whitespace changes, and comment modifications.  They are computed by
normalizing the code structure (stripping comments and whitespace) and
hashing the result with SHA-256.

PID Taxonomy (§68.2):
    - Code chunk (function/class): AST-normalized hash → survives formatting
    - Document chunk (prose): Content hash → exact match only
    - Memory item: Canonicalized text hash → prevents near-duplicate memories
    - Symbol (function name): FQN hash → survives file moves

PID Stability Contract (§68.5):
    ====================================================
    Scenario                          | PID Behavior
    ====================================================
    Identical code, different ws      | Same PID
    Identical code, different file    | Same PID
    Identical code, different lines   | Same PID
    Code with added blank lines only  | Same PID
    Code with changed variable name   | Different PID
    Code with changed logic           | Different PID
    Code with added parameter         | Different PID
    Code with reordered statements    | Different PID
    ====================================================

Collision Handling (§68.6):
    PIDs are NOT primary keys — ``entity_id`` (UUID4) is.  Duplicate PIDs
    indicate structurally identical entities (e.g., duplicated code across
    files) and may trigger ``DUPLICATE_OF`` edges rather than errors.

References:
    - Spec §68: Persistent Identifier (PID) System
    - Spec §55.3: PID field in ``meta_entities``
    - Spec §114.2: Code-specific PID integration
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


class PIDGenerator:
    """Generate Persistent Identifiers for code entities.

    PIDs are SHA-256 hashes of normalized code content, providing
    structural stability across whitespace, comment, and formatting changes.

    Usage::

        gen = PIDGenerator()

        # Code PID (survives formatting changes)
        pid = gen.compute_chunk_pid("def hello(): pass", "python")

        # Symbol PID (FQN-based)
        pid = gen.compute_symbol_pid("mypackage.auth.AuthManager.validate")

        # Document PID (exact content)
        pid = gen.compute_document_pid("Some prose text")

        # Memory PID (canonicalized)
        pid = gen.compute_memory_pid("User prefers Python")
    """

    HASH_ALGORITHM = "sha256"
    PID_PREFIX = "pid:"

    # Languages for which AST-aware comment stripping is available.
    # Full tree-sitter integration is deferred (§68.3); current implementation
    # uses regex patterns per language family.
    AST_LANGUAGES = {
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

    # ------------------------------------------------------------------
    # Primary PID methods
    # ------------------------------------------------------------------

    def compute_chunk_pid(
        self,
        content: str,
        language: str | None = None,
        ast_normalized: str | None = None,
    ) -> str:
        """Compute a PID for a code chunk.

        If an AST-normalized form is available (from tree-sitter or ANTLR),
        use it.  Otherwise, fall back to language-aware comment stripping
        + whitespace normalization.

        Args:
            content: Raw chunk content.
            language: Programming language (for selecting normalization).
            ast_normalized: Pre-normalized AST string (if available from
                the chunking engine).

        Returns:
            PID string in format ``"pid:<sha256hex>"``.

        PID Stability:
            Same code with different whitespace/comments → same PID.
            Code with changed variable names or logic → different PID.
        """
        if ast_normalized is not None:
            normalized = ast_normalized
        elif language and language.lower() in self.AST_LANGUAGES:
            normalized = self._normalize_ast(content, language.lower())
        else:
            normalized = self._normalize_content(content)

        hash_hex = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"{self.PID_PREFIX}{hash_hex}"

    def compute_symbol_pid(self, fqn: str) -> str:
        """Compute a PID for a symbol from its fully-qualified name.

        Args:
            fqn: Fully-qualified name (e.g., ``"mypackage.auth.AuthManager.validate"``).

        Returns:
            PID string in format ``"pid:<sha256hex>"``.
        """
        normalized = fqn.strip().lower()
        hash_hex = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"{self.PID_PREFIX}{hash_hex}"

    def compute_document_pid(self, content: str) -> str:
        """PID for document chunks: SHA-256 of raw content (no normalization).

        Document PIDs match only on exact content.  This is intentional —
        prose changes are always semantically significant.

        Args:
            content: Raw document content.

        Returns:
            PID string in format ``"pid:<sha256hex>"``.
        """
        hash_hex = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return f"{self.PID_PREFIX}{hash_hex}"

    def compute_memory_pid(self, text: str) -> str:
        """PID for memory items: SHA-256 of canonicalized text.

        Canonicalization: lowercase, strip, collapse whitespace.
        This prevents near-duplicate memories from creating separate entities.

        Args:
            text: Memory text content.

        Returns:
            PID string in format ``"pid:<sha256hex>"``.
        """
        canonical = " ".join(text.lower().strip().split())
        hash_hex = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"{self.PID_PREFIX}{hash_hex}"

    # ------------------------------------------------------------------
    # Normalization internals
    # ------------------------------------------------------------------

    def _normalize_ast(self, content: str, language: str) -> str:
        """Normalize code by stripping comments and whitespace.

        Strategy (§68.3):
            1. Strip comments using language-aware regex patterns.
            2. Collapse all whitespace sequences to single spaces.
            3. Strip leading/trailing whitespace from each line.
            4. Remove blank lines.
            5. Join with single newlines.

        This produces a canonical form that is invariant to:
            - Comment additions/removals
            - Indentation changes (tabs vs spaces)
            - Blank line additions/removals
            - Trailing whitespace

        Note:
            Full tree-sitter AST normalization is deferred to post-v1.0.
            Current implementation uses regex patterns per language family,
            ensuring PID generation works without optional dependencies.
        """
        # Phase 1: Strip comments (language-aware regex)
        stripped = self._strip_comments(content, language)

        # Phase 2: Normalize whitespace
        lines = stripped.splitlines()
        normalized_lines = []
        for line in lines:
            line = line.strip()
            if line:  # Skip blank lines
                # Collapse internal whitespace
                line = " ".join(line.split())
                normalized_lines.append(line)

        return "\n".join(normalized_lines)

    def _normalize_content(self, content: str) -> str:
        """Fallback normalization for non-parseable content.

        Strips leading/trailing whitespace per line, collapses blank lines,
        but does NOT strip comments (no language knowledge).

        Used when ``language`` is not in :attr:`AST_LANGUAGES` or is None.
        """
        lines = content.splitlines()
        normalized = []
        for line in lines:
            line = line.strip()
            if line:
                normalized.append(line)
        return "\n".join(normalized)

    def _strip_comments(self, content: str, language: str) -> str:
        """Strip comments using language-appropriate patterns.

        Current implementation uses regex patterns per language family.
        This is a pragmatic tradeoff: regex-based stripping handles the
        vast majority of real-world code correctly, and gracefully degrades
        for edge cases (comments inside strings).

        Note:
            [DEFERRED] Full tree-sitter integration for comment stripping
            would be more accurate but requires per-language parser binaries.
            The regex fallback ensures PID generation works without optional
            dependencies.
        """
        if language in ("c", "cpp", "java", "javascript", "typescript", "go", "rust"):
            # C-family: // line comments and /* block comments */
            content = re.sub(r"//[^\n]*", "", content)
            content = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
        elif language == "python":
            # Python: # line comments + triple-quote docstrings
            content = re.sub(r"#[^\n]*", "", content)
            content = re.sub(r'""".*?"""', "", content, flags=re.DOTALL)
            content = re.sub(r"'''.*?'''", "", content, flags=re.DOTALL)
        elif language == "ruby":
            # Ruby: # line comments + =begin/=end block comments
            content = re.sub(r"#[^\n]*", "", content)
            content = re.sub(r"^=begin\b.*?^=end\b", "", content, flags=re.DOTALL | re.MULTILINE)
        elif language == "php":
            # PHP: // and # line comments + /* block comments */
            content = re.sub(r"//[^\n]*", "", content)
            content = re.sub(r"#[^\n]*", "", content)
            content = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
        # else: no comment stripping (unknown language)
        return content


# Module-level singleton for convenience
pid_generator = PIDGenerator()
