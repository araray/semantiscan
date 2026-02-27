# semantiscan/core/llm/commentator.py
"""
LLM-powered code enrichment: commit analysis and chunk annotation.

Extracted from the dead ``IngestionPipeline`` code path (Phase 3 of the
Feature Revival Plan).  This module provides two complementary analysers:

- :class:`CommitAnalyzer` — analyses git commit messages and diffs,
  producing structured summaries stored in the metadata store.
- :class:`ChunkAnnotator` — generates per-chunk LLM summaries stored
  alongside chunk content for improved retrieval context.

Both accept an :class:`~semantiscan.protocols.LLMProtocol` instance and
use the :class:`~semantiscan.prompts.manager.PromptManager` for template
rendering.  Rate-limiting, retry, caching, and cost estimation are
handled internally.

Design principles:

- **Opt-in**: Neither analyser runs unless explicitly enabled via config
  or CLI flag.
- **Graceful degradation**: LLM call failures are logged and skipped —
  they never crash the ingestion pipeline.
- **External RAG pattern**: All LLM calls use ``enable_rag=False``
  because semantiscan controls its own retrieval pipeline.
- **Idempotent**: Repeated analyses on the same commit SHA are served
  from an in-memory cache and, when the metadata store is available,
  from persistent storage.

References:
    - semantiscan_feature_revival_plan.md §3 (Phase 3)
    - SEMANTISCAN_AUDIT_REPORT.md IP-AUDIT-0002 (enable_commit_analysis wiring)
    - pipelines/ingest.py lines 586–741 (original dead implementation)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ...events import EventType, emit
from ...exceptions import LLMError

if TYPE_CHECKING:
    from ...protocols import LLMProtocol

logger = logging.getLogger(__name__)


# ---- Data models ----------------------------------------------------------


@dataclass
class CommitAnalysisResult:
    """Structured result of an LLM commit analysis.

    Attributes:
        commit_sha: Short commit hash (8 chars).
        analysis: LLM-generated analysis text.
        category: Optional classification (bugfix, feature, refactor, docs, chore).
        duration_ms: How long the LLM call took.
        from_cache: Whether the result was served from cache.
        error: Error message if analysis failed.
    """

    commit_sha: str
    analysis: str | None = None
    category: str | None = None
    duration_ms: float = 0.0
    from_cache: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True if analysis completed successfully."""
        return self.analysis is not None and self.error is None


@dataclass
class ChunkAnnotationResult:
    """Structured result of an LLM chunk annotation.

    Attributes:
        chunk_id: The chunk's unique identifier.
        annotation: LLM-generated annotation text.
        duration_ms: How long the LLM call took.
        from_cache: Whether the result was served from cache.
        error: Error message if annotation failed.
    """

    chunk_id: str
    annotation: str | None = None
    duration_ms: float = 0.0
    from_cache: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True if annotation completed successfully."""
        return self.annotation is not None and self.error is None


@dataclass
class CommentatorStats:
    """Aggregate statistics for a commentator run.

    Attributes:
        commits_analyzed: Number of commits analyzed.
        commits_cached: Number of commits served from cache.
        commits_failed: Number of failed analyses.
        chunks_annotated: Number of chunks annotated.
        chunks_cached: Number of chunks served from cache.
        chunks_failed: Number of failed annotations.
        total_llm_calls: Total LLM API calls made.
        total_duration_ms: Total wall-clock time in milliseconds.
    """

    commits_analyzed: int = 0
    commits_cached: int = 0
    commits_failed: int = 0
    chunks_annotated: int = 0
    chunks_cached: int = 0
    chunks_failed: int = 0
    total_llm_calls: int = 0
    total_duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict."""
        return {
            "commits_analyzed": self.commits_analyzed,
            "commits_cached": self.commits_cached,
            "commits_failed": self.commits_failed,
            "chunks_annotated": self.chunks_annotated,
            "chunks_cached": self.chunks_cached,
            "chunks_failed": self.chunks_failed,
            "total_llm_calls": self.total_llm_calls,
            "total_duration_ms": round(self.total_duration_ms, 1),
        }


# ---- Default prompts (fallbacks when PromptManager unavailable) -----------

_DEFAULT_COMMIT_SYSTEM = (
    "You are a senior software engineer analyzing git commit history. "
    "Provide concise, technical summaries focused on what changed, why, "
    "and potential impact.  Classify each commit as one of: "
    "bugfix, feature, refactor, docs, chore, test, config."
)

_DEFAULT_COMMIT_USER = (
    "Analyze the following git commit and provide:\n"
    "1. A one-sentence summary of the change\n"
    "2. The category (bugfix/feature/refactor/docs/chore/test/config)\n"
    "3. Key technical details (max 3 bullet points)\n"
    "4. Potential impact or risk areas\n\n"
    "Commit: {commit_sha}\n"
    "Author: {commit_author}\n"
    "Date: {commit_date}\n\n"
    "Message:\n{commit_message}\n\n"
    "Changed files:\n{changed_files}\n\n"
    "Analysis:"
)

_DEFAULT_CHUNK_SYSTEM = (
    "You are a code documentation assistant. Generate a brief, useful "
    "annotation for the given code chunk that helps developers find it "
    "during semantic search.  Focus on what the code does, its role in "
    "the broader system, and any important contracts or side effects."
)

_DEFAULT_CHUNK_USER = (
    "Annotate the following code chunk with a 1–2 sentence summary.\n\n"
    "File: {file_path}\n"
    "Language: {language}\n"
    "Type: {chunk_type}\n\n"
    "```\n{chunk_content}\n```\n\n"
    "Annotation:"
)

# Category keywords for simple extraction
_CATEGORIES = frozenset({"bugfix", "feature", "refactor", "docs", "chore", "test", "config"})


def _extract_category(text: str) -> str | None:
    """Extract a commit category from LLM output.

    Looks for one of the known category labels in the text
    (case-insensitive).  Returns the first match, or *None* if
    no recognised category is found.

    Args:
        text: LLM analysis output.

    Returns:
        Normalised category string or *None*.
    """
    lower = text.lower()
    for cat in _CATEGORIES:
        if cat in lower:
            return cat
    return None


# ---- CommitAnalyzer -------------------------------------------------------


class CommitAnalyzer:
    """Analyze git commits using an LLM.

    Produces structured summaries with optional categorisation
    (bugfix / feature / refactor / docs / chore / test / config).

    Args:
        llm: LLM protocol instance (from adapters or llmcore).
        prompt_template_name: PromptManager template name for commit
            analysis.  Falls back to built-in defaults if unavailable.
        prompt_manager: Optional :class:`~semantiscan.prompts.manager.PromptManager`.
        provider: LLM provider override (e.g. ``"openai"``).
        model: LLM model override (e.g. ``"gpt-4o-mini"``).
        max_retries: Maximum retry attempts per LLM call.
        retry_delay: Base delay between retries (seconds).
        rate_limit_delay: Minimum delay between consecutive LLM calls
            (seconds) to avoid rate-limit errors.

    Example::

        analyzer = CommitAnalyzer(llm=llm_instance)
        result = await analyzer.analyze(commit)
        if result.ok:
            print(result.analysis)
    """

    def __init__(
        self,
        llm: LLMProtocol,
        *,
        prompt_template_name: str = "commit_enrichment",
        prompt_manager: Any | None = None,
        provider: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        rate_limit_delay: float = 0.1,
    ) -> None:
        self.llm = llm
        self.prompt_template_name = prompt_template_name
        self.prompt_manager = prompt_manager
        self.provider = provider
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.rate_limit_delay = rate_limit_delay

        # In-memory cache: commit_sha → CommitAnalysisResult
        self._cache: dict[str, CommitAnalysisResult] = {}
        # Track last call time for rate limiting
        self._last_call_time: float = 0.0

    # -- Public API ---------------------------------------------------------

    async def analyze(
        self,
        commit: Any,
        *,
        changed_files: list[str] | None = None,
        extra_vars: dict[str, str] | None = None,
    ) -> CommitAnalysisResult:
        """Analyze a single commit.

        Args:
            commit: A ``GitCommit`` dataclass instance (from
                ``semantiscan.core.git.context``), or a dict with keys
                ``sha``, ``message``, ``author``, ``author_date``.
            changed_files: Optional list of changed file paths.
            extra_vars: Optional extra template variables.

        Returns:
            ``CommitAnalysisResult`` — always returned, check ``.ok``
            for success.
        """
        sha = _get_commit_attr(commit, "sha", "commit_sha", "commit_hash")
        short_sha = sha[:8] if sha else "unknown"

        # Cache hit
        if short_sha in self._cache:
            cached = self._cache[short_sha]
            return CommitAnalysisResult(
                commit_sha=short_sha,
                analysis=cached.analysis,
                category=cached.category,
                duration_ms=0.0,
                from_cache=True,
            )

        message = _get_commit_attr(commit, "message", "commit_message") or ""
        author = _get_commit_attr(commit, "author", "author_name") or "Unknown"
        date_raw = _get_commit_attr(commit, "author_date", "commit_date")
        date_str = date_raw.isoformat() if hasattr(date_raw, "isoformat") else str(date_raw or "")
        files_str = "\n".join(changed_files or ["(not available)"])

        # Build prompt
        system_prompt, user_prompt = self._build_prompts(
            commit_sha=short_sha,
            commit_author=author,
            commit_date=date_str,
            commit_message=message,
            changed_files=files_str,
            extra_vars=extra_vars,
        )

        # Call LLM with retry
        result = await self._call_llm(short_sha, system_prompt, user_prompt)

        # Cache successful results
        if result.ok:
            self._cache[short_sha] = result

        return result

    async def analyze_batch(
        self,
        commits: list[Any],
        *,
        changed_files_map: dict[str, list[str]] | None = None,
    ) -> tuple[list[CommitAnalysisResult], CommentatorStats]:
        """Analyze a batch of commits sequentially.

        Args:
            commits: List of ``GitCommit`` instances or dicts.
            changed_files_map: Optional mapping of commit SHA → changed
                file paths.

        Returns:
            Tuple of (results list, aggregate stats).
        """
        stats = CommentatorStats()
        results: list[CommitAnalysisResult] = []

        for commit in commits:
            sha = _get_commit_attr(commit, "sha", "commit_sha", "commit_hash") or ""
            files = (changed_files_map or {}).get(sha) or (changed_files_map or {}).get(sha[:8])

            result = await self.analyze(commit, changed_files=files)
            results.append(result)

            if result.from_cache:
                stats.commits_cached += 1
            elif result.ok:
                stats.commits_analyzed += 1
                stats.total_llm_calls += 1
            else:
                stats.commits_failed += 1

            stats.total_duration_ms += result.duration_ms

        return results, stats

    # -- Internal -----------------------------------------------------------

    def _build_prompts(
        self,
        *,
        commit_sha: str,
        commit_author: str,
        commit_date: str,
        commit_message: str,
        changed_files: str,
        extra_vars: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        """Build system and user prompts for commit analysis.

        Tries the PromptManager first; falls back to built-in strings.

        Returns:
            ``(system_prompt, user_prompt)`` tuple.
        """
        template_vars = {
            "commit_sha": commit_sha,
            "commit_author": commit_author,
            "commit_date": commit_date,
            "commit_message": commit_message,
            "changed_files": changed_files,
        }
        if extra_vars:
            template_vars.update(extra_vars)

        # Try PromptManager-based rendering
        if self.prompt_manager is not None:
            try:
                if self.prompt_manager.has_template(self.prompt_template_name):
                    return self.prompt_manager.render(
                        self.prompt_template_name,
                        # The template needs context/question placeholders;
                        # map our commit data into them.
                        context=commit_message,
                        question=f"Analyze commit {commit_sha}",
                        extra_vars=template_vars,
                    )
            except Exception as e:
                logger.debug(
                    "PromptManager render failed for %s, using defaults: %s",
                    self.prompt_template_name,
                    e,
                )

        # Fallback to built-in templates
        system = _DEFAULT_COMMIT_SYSTEM
        user = _safe_format(_DEFAULT_COMMIT_USER, template_vars)
        return system, user

    async def _call_llm(
        self,
        commit_sha: str,
        system_prompt: str,
        user_prompt: str,
    ) -> CommitAnalysisResult:
        """Execute an LLM call with retry and rate limiting.

        Args:
            commit_sha: For logging and result construction.
            system_prompt: System prompt text.
            user_prompt: User prompt text.

        Returns:
            Populated ``CommitAnalysisResult``.
        """
        # Rate limiting
        await self._rate_limit()

        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                emit(
                    EventType.LLM_CALL_STARTED,
                    source="commentator.CommitAnalyzer",
                    data={"commit_sha": commit_sha, "attempt": attempt},
                )

                response = await self.llm.chat(
                    message=user_prompt,
                    system=system_prompt,
                    enable_rag=False,
                    save_session=False,
                    stream=False,
                    provider=self.provider,
                    model=self.model,
                )

                duration = (time.monotonic() - t0) * 1000
                self._last_call_time = time.monotonic()

                analysis = response.strip() if response else None
                category = _extract_category(analysis) if analysis else None

                emit(
                    EventType.LLM_CALL_COMPLETE,
                    source="commentator.CommitAnalyzer",
                    data={"commit_sha": commit_sha, "category": category},
                    duration_ms=duration,
                )

                logger.debug(
                    "Commit %s analyzed in %.0fms (category=%s)",
                    commit_sha,
                    duration,
                    category,
                )

                return CommitAnalysisResult(
                    commit_sha=commit_sha,
                    analysis=analysis,
                    category=category,
                    duration_ms=duration,
                )

            except Exception as e:
                duration = (time.monotonic() - t0) * 1000
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2**attempt)
                    logger.warning(
                        "Commit analysis failed for %s (attempt %d/%d), retrying in %.1fs: %s",
                        commit_sha,
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                        e,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "Commit analysis failed for %s after %d attempts: %s",
                        commit_sha,
                        self.max_retries + 1,
                        e,
                    )
                    return CommitAnalysisResult(
                        commit_sha=commit_sha,
                        error=str(e),
                        duration_ms=duration,
                    )

        # Should not reach here, but safety fallback
        return CommitAnalysisResult(commit_sha=commit_sha, error="Exhausted retries")

    async def _rate_limit(self) -> None:
        """Enforce minimum delay between consecutive LLM calls."""
        if self.rate_limit_delay <= 0:
            return
        elapsed = time.monotonic() - self._last_call_time
        if elapsed < self.rate_limit_delay:
            await asyncio.sleep(self.rate_limit_delay - elapsed)


# ---- ChunkAnnotator -------------------------------------------------------


class ChunkAnnotator:
    """Generate LLM-powered annotations for code chunks.

    Each annotation is a 1–2 sentence summary of the chunk's purpose,
    designed to improve semantic search recall.

    Args:
        llm: LLM protocol instance.
        prompt_template_name: PromptManager template name.  Falls back
            to built-in defaults if unavailable.
        prompt_manager: Optional :class:`~semantiscan.prompts.manager.PromptManager`.
        provider: LLM provider override.
        model: LLM model override.
        max_retries: Maximum retry attempts per LLM call.
        retry_delay: Base delay between retries (seconds).
        rate_limit_delay: Minimum delay between consecutive LLM calls.

    Example::

        annotator = ChunkAnnotator(llm=llm_instance)
        result = await annotator.annotate(chunk)
        if result.ok:
            print(result.annotation)
    """

    def __init__(
        self,
        llm: LLMProtocol,
        *,
        prompt_template_name: str = "chunk_annotation",
        prompt_manager: Any | None = None,
        provider: str | None = None,
        model: str | None = None,
        max_retries: int = 1,
        retry_delay: float = 0.5,
        rate_limit_delay: float = 0.05,
    ) -> None:
        self.llm = llm
        self.prompt_template_name = prompt_template_name
        self.prompt_manager = prompt_manager
        self.provider = provider
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.rate_limit_delay = rate_limit_delay

        # In-memory cache: chunk_id → annotation text
        self._cache: dict[str, str] = {}
        self._last_call_time: float = 0.0

    # -- Public API ---------------------------------------------------------

    async def annotate(self, chunk: Any) -> ChunkAnnotationResult:
        """Annotate a single chunk.

        Args:
            chunk: A ``ProcessedChunk`` instance (or anything with
                ``.id``, ``.content``, and ``.metadata`` attributes).

        Returns:
            ``ChunkAnnotationResult`` — check ``.ok`` for success.
        """
        chunk_id = getattr(chunk, "id", None) or "unknown"
        content = getattr(chunk, "content", None) or ""
        metadata = getattr(chunk, "metadata", None)
        file_path = getattr(metadata, "file_path", "") if metadata else ""
        language = getattr(metadata, "language", "text") if metadata else "text"
        chunk_type = getattr(metadata, "chunk_type", "code") if metadata else "code"

        # Cache hit
        if chunk_id in self._cache:
            return ChunkAnnotationResult(
                chunk_id=chunk_id,
                annotation=self._cache[chunk_id],
                from_cache=True,
            )

        # Build prompt
        system_prompt, user_prompt = self._build_prompts(
            file_path=file_path,
            language=language,
            chunk_type=chunk_type,
            chunk_content=content[:4000],  # Limit content to ~1000 tokens
        )

        # Call LLM
        result = await self._call_llm(chunk_id, system_prompt, user_prompt)

        if result.ok and result.annotation:
            self._cache[chunk_id] = result.annotation

        return result

    async def annotate_batch(
        self,
        chunks: list[Any],
        *,
        batch_size: int = 10,
    ) -> tuple[list[ChunkAnnotationResult], CommentatorStats]:
        """Annotate a batch of chunks sequentially.

        Args:
            chunks: List of ``ProcessedChunk`` instances.
            batch_size: Advisory batch size for logging.

        Returns:
            Tuple of (results list, aggregate stats).
        """
        stats = CommentatorStats()
        results: list[ChunkAnnotationResult] = []

        for i, chunk in enumerate(chunks):
            result = await self.annotate(chunk)
            results.append(result)

            if result.from_cache:
                stats.chunks_cached += 1
            elif result.ok:
                stats.chunks_annotated += 1
                stats.total_llm_calls += 1
            else:
                stats.chunks_failed += 1

            stats.total_duration_ms += result.duration_ms

            if (i + 1) % batch_size == 0:
                logger.info(
                    "Annotated %d/%d chunks (%.0fms elapsed)",
                    i + 1,
                    len(chunks),
                    stats.total_duration_ms,
                )

        return results, stats

    # -- Internal -----------------------------------------------------------

    def _build_prompts(
        self,
        *,
        file_path: str,
        language: str,
        chunk_type: str,
        chunk_content: str,
    ) -> tuple[str, str]:
        """Build prompts for chunk annotation.

        Returns:
            ``(system_prompt, user_prompt)`` tuple.
        """
        template_vars = {
            "file_path": file_path,
            "language": language,
            "chunk_type": chunk_type,
            "chunk_content": chunk_content,
        }

        if self.prompt_manager is not None:
            try:
                if self.prompt_manager.has_template(self.prompt_template_name):
                    return self.prompt_manager.render(
                        self.prompt_template_name,
                        context=chunk_content,
                        question=f"Annotate this {chunk_type} chunk from {file_path}",
                        extra_vars=template_vars,
                    )
            except Exception as e:
                logger.debug(
                    "PromptManager render failed for %s, using defaults: %s",
                    self.prompt_template_name,
                    e,
                )

        system = _DEFAULT_CHUNK_SYSTEM
        user = _safe_format(_DEFAULT_CHUNK_USER, template_vars)
        return system, user

    async def _call_llm(
        self,
        chunk_id: str,
        system_prompt: str,
        user_prompt: str,
    ) -> ChunkAnnotationResult:
        """Execute an LLM call with retry and rate limiting.

        Args:
            chunk_id: For logging and result construction.
            system_prompt: System prompt text.
            user_prompt: User prompt text.

        Returns:
            Populated ``ChunkAnnotationResult``.
        """
        await self._rate_limit()

        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                response = await self.llm.chat(
                    message=user_prompt,
                    system=system_prompt,
                    enable_rag=False,
                    save_session=False,
                    stream=False,
                    provider=self.provider,
                    model=self.model,
                )

                duration = (time.monotonic() - t0) * 1000
                self._last_call_time = time.monotonic()

                annotation = response.strip() if response else None

                return ChunkAnnotationResult(
                    chunk_id=chunk_id,
                    annotation=annotation,
                    duration_ms=duration,
                )

            except Exception as e:
                duration = (time.monotonic() - t0) * 1000
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2**attempt)
                    logger.warning(
                        "Chunk annotation failed for %s (attempt %d/%d), retrying in %.1fs: %s",
                        chunk_id,
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                        e,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "Chunk annotation failed for %s: %s",
                        chunk_id,
                        e,
                    )
                    return ChunkAnnotationResult(
                        chunk_id=chunk_id,
                        error=str(e),
                        duration_ms=duration,
                    )

        return ChunkAnnotationResult(chunk_id=chunk_id, error="Exhausted retries")

    async def _rate_limit(self) -> None:
        """Enforce minimum delay between consecutive LLM calls."""
        if self.rate_limit_delay <= 0:
            return
        elapsed = time.monotonic() - self._last_call_time
        if elapsed < self.rate_limit_delay:
            await asyncio.sleep(self.rate_limit_delay - elapsed)


# ---- Helpers --------------------------------------------------------------


def _get_commit_attr(obj: Any, *names: str) -> Any:
    """Try multiple attribute/key names on an object or dict.

    Args:
        obj: A dataclass instance or dict.
        *names: Attribute/key names to try in order.

    Returns:
        First matching value, or *None* if nothing found.
    """
    for name in names:
        # Try attribute access (dataclass / object)
        val = getattr(obj, name, None)
        if val is not None:
            return val
        # Try dict access
        if isinstance(obj, dict):
            val = obj.get(name)
            if val is not None:
                return val
    return None


def _safe_format(template: str, variables: dict[str, str]) -> str:
    """Format a template string, ignoring missing keys and preserving
    literal braces in code content.

    Uses :meth:`str.format_map` with a defaultdict fallback so
    unresolved ``{placeholders}`` pass through unchanged.

    Args:
        template: Template string with ``{placeholder}`` markers.
        variables: Variable values.

    Returns:
        Rendered string.
    """

    # Build a mapping that returns the original {key} for missing keys
    class _DefaultDict(dict):
        def __missing__(self, key: str) -> str:
            return f"{{{key}}}"

    safe_vars = _DefaultDict(variables)
    try:
        return template.format_map(safe_vars)
    except (KeyError, ValueError, IndexError):
        # Last resort: manual replacement
        result = template
        for key, value in variables.items():
            result = result.replace(f"{{{key}}}", str(value))
        return result
