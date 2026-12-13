# semantiscan/cli/context.py
"""
GlobalContext: Lazy resource initialization for CLI commands.

Expensive resources (LLM, embedder, storage) are only created
when a command actually needs them, not at startup.

This means ``semantiscan config show`` starts instantly,
while ``semantiscan ask ...`` initializes llmcore on first use.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 34
    - Continuation Guide Appendix E (practical adaptations)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# --- log_display import with fallback for standalone usage ---
try:
    from llmcore.logging_config import log_display as _log_display
except ImportError:

    def _log_display(
        _logger: logging.Logger, level: int, msg: str, *args: Any, **kwargs: Any
    ) -> None:
        """Fallback when llmcore is not installed."""
        _logger.log(level, msg, *args, **kwargs)


def _log_display_safe(
    _logger: logging.Logger, level: int, msg: str, *args: Any, **kwargs: Any
) -> None:
    """Emit a display-flagged log message, safe for any environment."""
    try:
        _log_display(_logger, level, msg, *args, **kwargs)
    except Exception:
        _logger.log(level, msg, *args, **kwargs)


@dataclass
class GlobalContext:
    """Shared context for all CLI commands.

    Resources are initialized lazily on first access.
    Lightweight commands (``config show``, ``version``) never
    trigger expensive initialization.

    Attributes:
        config_path: Path to TOML configuration file override.
        default_collection: Default collection name from ``--collection``.
        verbose: Verbosity level (0=normal, 1+=debug).
        quiet: Suppress non-essential output.
        json_output: Emit JSON instead of Rich output.
        no_color: Disable ANSI colors.
        provider_override: Override LLM provider (e.g. "ollama", "openai").
        model_override: Override LLM model name.
        embedding_model_override: Override embedding model name.
    """

    # CLI options
    config_path: str | None = None
    default_collection: str | None = None
    verbose: int = 0
    quiet: bool = False
    json_output: bool = False
    no_color: bool = False
    provider_override: str | None = None
    model_override: str | None = None
    embedding_model_override: str | None = None

    # Lazy resources (initialized on first access)
    _llmcore_instance: Any | None = field(default=None, repr=False)
    _adapters: dict[str, Any] | None = field(default=None, repr=False)
    _config: dict[str, Any] | None = field(default=None, repr=False)
    _console: Any | None = field(default=None, repr=False)
    _meta_store_v2: Any | None = field(default=None, repr=False)
    _graph_store_inst: Any | None = field(default=None, repr=False)

    # -------------------------------------------------------------------------
    # Properties — lazy initialization
    # -------------------------------------------------------------------------

    @property
    def console(self) -> Any:
        """Rich console for output (lazy)."""
        if self._console is None:
            from rich.console import Console

            self._console = Console(
                no_color=self.no_color,
                quiet=self.quiet,
            )
        return self._console

    @property
    def config(self) -> dict[str, Any]:
        """Loaded configuration dict (lazy).

        Uses confy ``Config`` with ``app_defaults`` when available,
        falling back to standalone defaults for dev/testing without confy.
        """
        if self._config is None:
            self._config = self._load_config()
        return self._config

    def _load_config(self) -> dict[str, Any]:
        """Load config via confy (preferred) or standalone fallback."""
        try:
            from confy.loader import Config

            from ..config.loader import DEFAULT_CONFIG, normalize_config

            file_paths: list[str | tuple[str, str]] = []
            if self.config_path:
                file_paths.append((str(self.config_path), "semantiscan"))

            cfg = Config(
                app_defaults={"semantiscan": DEFAULT_CONFIG},
                file_paths=file_paths or None,
                app_prefixes={"semantiscan": "SEMANTISCAN"},
                load_dotenv_file=True,
            )
            section = cfg.app("semantiscan")
            result = section.as_dict() if hasattr(section, "as_dict") else dict(section)
            return normalize_config(result)

        except ImportError:
            # confy not available — minimal standalone fallback
            logger.debug("confy not available, using default config")
            from copy import deepcopy

            from ..config.loader import DEFAULT_CONFIG

            return deepcopy(DEFAULT_CONFIG)

    @property
    def collection(self) -> str:
        """Active collection name.

        Priority: CLI ``--collection`` > config file > fallback "default".
        """
        if self.default_collection:
            return self.default_collection
        return self._cfg("storage", "collection_name", default="default")

    @property
    def llmcore(self) -> Any:
        """Lazily initialized llmcore instance."""
        if self._llmcore_instance is None:
            self._llmcore_instance = self._init_llmcore()
        return self._llmcore_instance

    @property
    def embedder(self) -> Any:
        """Embedding adapter (lazy, via llmcore or standalone fallback)."""
        return self._get_adapters()["embedder"]

    @property
    def storage(self) -> Any:
        """Vector store adapter (lazy, via llmcore or standalone fallback)."""
        return self._get_adapters()["storage"]

    @property
    def llm(self) -> Any:
        """LLM adapter (lazy, via llmcore)."""
        return self._get_adapters()["llm"]

    @property
    def tokenizer(self) -> Any:
        """Tokenizer adapter (lazy, via llmcore or standalone fallback)."""
        return self._get_adapters()["tokenizer"]

    # -------------------------------------------------------------------------
    # Config helpers
    # -------------------------------------------------------------------------

    def _cfg(self, *keys: str, default: Any = None) -> Any:
        """Nested config dict access.

        Args:
            *keys: Path segments into the config dict.
            default: Fallback value if path not found.

        Returns:
            The value at the given path, or *default*.
        """
        val: Any = self.config
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                return default
        return val if val is not None else default

    @property
    def default_top_k(self) -> int:
        """Default top-k from config."""
        return int(self._cfg("retrieval", "top_k", default=10))

    @property
    def default_strategy(self) -> str:
        """Default retrieval strategy from config."""
        return str(self._cfg("retrieval", "strategy", default="hybrid"))

    @property
    def show_sources(self) -> bool:
        """Whether to show sources by default."""
        return bool(self._cfg("output", "show_sources", default=True))

    @property
    def retrieval_config(self) -> dict[str, Any]:
        """Strategy-specific retrieval config extracted from AppConfig.

        Wires the following config fields to the retrieval factory
        (IP-AUDIT-0002 resolution):

        - ``retrieval.hybrid_dense_weight`` → ``semantic_weight``
        - ``retrieval.hyde_num_hypothetical_docs`` → ``num_hypotheticals``
        - ``retrieval.multiquery_num_queries`` → ``num_queries``
        """
        cfg: dict[str, Any] = {}

        # Hybrid strategy weights
        weight = self._cfg("retrieval", "hybrid_dense_weight", default=None)
        if weight is not None:
            weight = float(weight)
            cfg["semantic_weight"] = weight
            cfg["keyword_weight"] = round(1.0 - weight, 4)

        # HyDE doc count
        hyde_docs = self._cfg("retrieval", "hyde_num_hypothetical_docs", default=None)
        if hyde_docs is not None:
            cfg["num_hypotheticals"] = int(hyde_docs)

        # Multi-query expansion count
        mq_count = self._cfg("retrieval", "multiquery_num_queries", default=None)
        if mq_count is not None:
            cfg["num_queries"] = int(mq_count)

        return cfg

    # ---- Cache config wiring (IP-AUDIT-0002) ----

    @property
    def embedding_cache(self) -> Any:
        """Embedding cache instance (lazy, config-driven).

        Reads ``cache.embedding_cache_enabled``, ``cache.embedding_cache_path``,
        and ``cache.embedding_cache_max_entries`` from config.
        Returns ``None`` when disabled or config missing.
        """
        if not hasattr(self, "_embedding_cache"):
            enabled = self._cfg("cache", "embedding_cache_enabled", default=False)
            if enabled:
                try:
                    from ..cache.embedding_cache import EmbeddingCache

                    path = self._cfg("cache", "embedding_cache_path", default=":memory:")
                    max_entries = self._cfg("cache", "embedding_cache_max_entries", default=None)
                    max_entries = int(max_entries) if max_entries else None
                    self._embedding_cache: Any = EmbeddingCache(
                        db_path=path or ":memory:",
                        max_entries=max_entries,
                    )
                    logger.debug("Embedding cache enabled (path=%s, max=%s)", path, max_entries)
                except Exception as e:
                    logger.warning("Failed to create embedding cache: %s", e)
                    self._embedding_cache = None
            else:
                self._embedding_cache = None
        return self._embedding_cache

    @property
    def query_cache(self) -> Any:
        """Query result cache instance (lazy, config-driven).

        Reads ``cache.query_cache_enabled``, ``cache.query_cache_ttl_seconds``,
        and ``cache.query_cache_max_entries`` from config.
        Returns ``None`` when disabled or config missing.
        """
        if not hasattr(self, "_query_cache"):
            enabled = self._cfg("cache", "query_cache_enabled", default=False)
            if enabled:
                try:
                    from ..cache.query_cache import QueryCache

                    ttl = self._cfg("cache", "query_cache_ttl_seconds", default=300)
                    max_entries = self._cfg("cache", "query_cache_max_entries", default=256)
                    self._query_cache: Any = QueryCache(
                        ttl_seconds=float(ttl),
                        max_entries=int(max_entries),
                    )
                    logger.debug("Query cache enabled (ttl=%ss, max=%s)", ttl, max_entries)
                except Exception as e:
                    logger.warning("Failed to create query cache: %s", e)
                    self._query_cache = None
            else:
                self._query_cache = None
        return self._query_cache

    @property
    def metadata_db_path(self) -> str | None:
        """Resolve the metadata store database path from config.

        Reads ``metadata_store.enable`` and ``metadata_store.path`` from
        the config.  Returns *None* when disabled or unconfigured.
        """
        if not hasattr(self, "_metadata_db_path"):
            enabled = self._cfg("metadata_store", "enable", default=False)
            if enabled:
                path = self._cfg("metadata_store", "path", default=None)
                self._metadata_db_path: str | None = str(path) if path else None
            else:
                self._metadata_db_path = None
        return self._metadata_db_path

    # ---- MetaStore v2 & Graph Store (Phase 9C+ CLI integration) ----

    async def get_meta_store_v2(self) -> Any:
        """Lazily create and cache a MetaStore v2 (``SqliteMetaStore``).

        Reads the ``metastore`` config section for backend selection
        and path.  Schema is ensured on first call.

        Returns:
            An initialized ``MetaStoreProtocol`` implementation,
            or ``None`` if creation fails.
        """
        if self._meta_store_v2 is not None:
            return self._meta_store_v2

        try:
            from pathlib import Path as _P

            ms_cfg = self.config.get("metastore", {})
            backend = ms_cfg.get("backend", "sqlite") if isinstance(ms_cfg, dict) else "sqlite"

            if backend == "sqlite":
                from ..metastore import SqliteMetaStore

                db_path = (
                    ms_cfg.get("sqlite_path", "~/.llmcore/metastore.db")
                    if isinstance(ms_cfg, dict)
                    else "~/.llmcore/metastore.db"
                )
                db_path = str(_P(db_path).expanduser())
                _P(db_path).parent.mkdir(parents=True, exist_ok=True)

                store = SqliteMetaStore(db_path)
                await store.ensure_schema()
                self._meta_store_v2 = store
                logger.debug("MetaStore v2 initialized (sqlite: %s)", db_path)
            elif backend == "postgres":
                from ..metastore import PostgresMetaStore

                pg_url = ms_cfg.get("postgres_url") if isinstance(ms_cfg, dict) else None
                if not pg_url:
                    logger.warning("PostgreSQL MetaStore URL not configured")
                    return None

                store = PostgresMetaStore(pg_url)
                await store.ensure_schema()
                self._meta_store_v2 = store
                logger.debug("MetaStore v2 initialized (postgres)")
            else:
                logger.warning("Unknown MetaStore backend: %s", backend)
                return None

        except Exception as e:
            logger.debug("MetaStore v2 unavailable: %s", e)
            return None

        return self._meta_store_v2

    async def get_graph_store(self) -> Any:
        """Lazily create and cache a graph store via ``GraphStoreFactory``.

        Requires ``graph.enabled = true`` in config.  When the backend
        is ``metadata_store`` (default), a ``MetaStore v2`` is created
        first and wrapped in a ``MetaStoreGraphAdapter``.

        Returns:
            A ``GraphStoreProtocol`` implementation, or ``None`` if
            graph features are disabled or creation fails.
        """
        if self._graph_store_inst is not None:
            return self._graph_store_inst

        graph_cfg = self.config.get("graph", {})
        if not graph_cfg.get("enabled", False):
            logger.debug("Graph features disabled (graph.enabled=false)")
            return None

        try:
            from ..graph.factory import GraphStoreFactory

            # For metadata_store backend, we need a MetaStore v2
            meta_store = None
            backend = graph_cfg.get("backend", "metadata_store")
            if backend == "metadata_store":
                meta_store = await self.get_meta_store_v2()
                if meta_store is None:
                    logger.warning(
                        "Graph backend is 'metadata_store' but MetaStore v2 "
                        "could not be initialized.  Graph features disabled."
                    )
                    return None

            gs = GraphStoreFactory.create(
                config=self.config,
                meta_store=meta_store,
            )
            self._graph_store_inst = gs
            logger.debug("Graph store initialized (backend=%s)", backend)
            return gs

        except Exception as e:
            logger.debug("Graph store creation failed: %s", e)
            return None

    # -------------------------------------------------------------------------
    # Resource initialization
    # -------------------------------------------------------------------------

    def _get_adapters(self) -> dict[str, Any]:
        """Get or create protocol adapters.

        Uses ``create_adapters_from_llmcore()`` when llmcore is available,
        falling back to standalone in-memory adapters for testing/dev.
        """
        if self._adapters is None:
            try:
                llm_inst = self.llmcore
                from ..adapters.llmcore_adapter import create_adapters_from_llmcore

                self._adapters = create_adapters_from_llmcore(
                    llm_inst,
                    embedding_model=self.embedding_model_override,
                    provider=self.provider_override,
                    model=self.model_override,
                )
            except Exception as e:
                logger.warning(f"llmcore adapters unavailable ({e}), using standalone")
                self._adapters = self._standalone_adapters()
        return self._adapters

    def _configure_logging(self) -> None:
        """Configure unified logging via llmcore's logging manager.

        Must be called BEFORE ``LLMCore.create()`` so that initialization
        messages respect the configured console/file levels.

        CLI flags override config-file settings:
          * ``-v``       → console at INFO
          * ``-vv``      → console at DEBUG
          * ``--quiet``  → console disabled
          * (default)    → console at WARNING (per config / llmcore default)
        """
        import warnings

        # Suppress psycopg_pool deprecation warning (not ours to fix)
        warnings.filterwarnings(
            "ignore",
            message="opening the async pool.*",
            category=RuntimeWarning,
            module="psycopg_pool",
        )

        try:
            from llmcore.logging_config import configure_logging
        except ImportError:
            # llmcore not installed — configure stdlib logging from semantiscan config
            # (IP-AUDIT-0002: wire logging config fields)
            self._configure_stdlib_logging()
            return

        # Build logging config overrides from CLI flags
        log_overrides: dict[str, Any] = {}
        if self.verbose >= 2:
            log_overrides["console_enabled"] = True
            log_overrides["console_level"] = "DEBUG"
        elif self.verbose == 1:
            log_overrides["console_enabled"] = True
            log_overrides["console_level"] = "INFO"
        elif self.quiet:
            log_overrides["console_enabled"] = False
        # else: use config-file values (default console_level is WARNING)

        configure_logging(
            app_name="semantiscan",
            config=log_overrides or None,
            config_file_path=self.config_path,
        )

    def _configure_stdlib_logging(self) -> None:
        """Fallback logging setup using stdlib when llmcore is unavailable.

        Reads from the semantiscan dict config ``logging`` section.
        Uses Pydantic-aligned field names (``log_level_console``,
        ``log_file_enabled``, ``log_directory``, ``log_filename_template``,
        ``log_level_file``, ``log_format``) with fallback to legacy aliases
        (``level``, ``file``, ``format``) for backward compatibility.
        """
        import datetime
        import os

        log_cfg = self.config.get("logging", {})

        # -- Console level: CLI flags > log_level_console > legacy "level" > default
        if self.verbose >= 2:
            console_level = "DEBUG"
        elif self.verbose == 1:
            console_level = "INFO"
        elif self.quiet:
            console_level = "WARNING"
        else:
            console_level = log_cfg.get("log_level_console", log_cfg.get("level", "INFO"))

        root = logging.getLogger()
        root.setLevel(logging.DEBUG)  # Let handlers filter

        # -- Console handler
        if not self.quiet:
            fmt = log_cfg.get(
                "log_format",
                log_cfg.get("format", "%(asctime)s [%(levelname)-8s] %(name)s - %(message)s"),
            )
            handler = logging.StreamHandler()
            handler.setLevel(getattr(logging, console_level.upper(), logging.INFO))
            handler.setFormatter(logging.Formatter(fmt))
            root.addHandler(handler)

        # -- File handler
        # Priority: log_file_enabled + log_directory + log_filename_template,
        # falling back to legacy "file" key for backward compat.
        file_enabled = log_cfg.get("log_file_enabled", False)
        legacy_file = log_cfg.get("file")

        if file_enabled or legacy_file:
            try:
                if legacy_file and not file_enabled:
                    # Legacy path: explicit file= key
                    log_file_path = legacy_file
                else:
                    # Pydantic-aligned path: directory + template
                    log_dir = log_cfg.get("log_directory", "./semantiscan_logs")
                    template = log_cfg.get(
                        "log_filename_template",
                        "semantiscan_{timestamp:%Y%m%d_%H%M%S}.log",
                    )
                    # Expand ~ and resolve
                    log_dir = os.path.expanduser(log_dir)
                    os.makedirs(log_dir, exist_ok=True)
                    # Render the template with a timestamp variable
                    filename = template.format(timestamp=datetime.datetime.now())
                    log_file_path = os.path.join(log_dir, filename)

                # Ensure parent dir exists
                parent = os.path.dirname(log_file_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)

                file_level = log_cfg.get("log_level_file", "DEBUG")
                file_fmt = log_cfg.get(
                    "log_format",
                    log_cfg.get(
                        "format",
                        "%(asctime)s [%(levelname)-8s] %(name)s - %(message)s",
                    ),
                )
                fh = logging.FileHandler(log_file_path)
                fh.setLevel(getattr(logging, file_level.upper(), logging.DEBUG))
                fh.setFormatter(logging.Formatter(file_fmt))
                root.addHandler(fh)
                logger.debug("File logging enabled: %s (level=%s)", log_file_path, file_level)
            except Exception as e:
                logger.debug("Could not configure file logging: %s", e)

    def _init_llmcore(self) -> Any:
        """Initialize an llmcore ``LLMCore`` instance.

        LLMCore uses an async factory (``LLMCore.create()``).  When called
        from within a running event loop (the normal case — CLI commands
        use ``asyncio.run``), we offload the creation to a worker thread
        so we can ``await`` without nesting event loops.

        Raises:
            click.Abort: If initialization fails and no fallback.
        """
        # Configure logging BEFORE LLMCore.create() to suppress init spam
        self._configure_logging()

        if not self.quiet:
            self.console.print("[dim]Initializing llmcore...[/dim]", highlight=False)
        _log_display_safe(logger, logging.INFO, "Initializing llmcore...")
        try:
            import asyncio
            import concurrent.futures

            from llmcore import LLMCore

            # Build config_overrides for any CLI-level provider/model overrides
            config_overrides: dict[str, str] = {}
            if self.provider_override:
                config_overrides["llmcore.default_provider"] = self.provider_override
            if self.model_override:
                # Per-provider default_model is the canonical path; set the
                # override as a top-level hint that LLMCore can pick up.
                config_overrides["llmcore.default_model"] = self.model_override

            async def _create() -> Any:
                return await LLMCore.create(
                    config_file_path=self.config_path,
                    config_overrides=config_overrides or None,
                )

            # Determine whether we are already inside an event loop
            try:
                asyncio.get_running_loop()
                # Inside a running loop — run creation in a separate thread
                # with its own event loop to avoid "cannot nest asyncio.run".
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, _create())
                    instance = future.result(timeout=60)
            except RuntimeError:
                # No running loop — safe to use asyncio.run() directly
                instance = asyncio.run(_create())

            return instance
        except ImportError:
            self.console.print(
                "[yellow]llmcore not installed — using standalone adapters.[/yellow]"
            )
            self.console.print("[dim]Install with: pip install semantiscan[llmcore][/dim]")
            return None
        except Exception as e:
            self.console.print(f"[red]Failed to initialize llmcore: {e}[/red]")
            self.console.print("[yellow]Falling back to standalone adapters.[/yellow]")
            return None

    @staticmethod
    def _standalone_adapters() -> dict[str, Any]:
        """Create standalone in-memory adapters for dev/testing.

        These allow the CLI to run without llmcore installed, using
        simple deterministic implementations.
        """
        from ..adapters.standalone import (
            InMemoryVectorStore,
            SimpleEmbedder,
            SimpleTokenizer,
        )

        class _StandaloneLLM:
            """Minimal LLM stub for CLI testing."""

            async def chat(
                self,
                message: str,
                *,
                system: str | None = None,
                session_id: str | None = None,
                enable_rag: bool = False,
                stream: bool = False,
            ) -> str:
                if stream:
                    raise RuntimeError(
                        "LLM not available in standalone mode. "
                        "Install namandu-llmcore and configure a provider to use streaming."
                    )
                raise RuntimeError(
                    "LLM not available in standalone mode. "
                    "Install namandu-llmcore and configure a provider to use the 'ask' command. "
                    "The 'query' command works without an LLM."
                )

        return {
            "embedder": SimpleEmbedder(dim=384),
            "storage": InMemoryVectorStore(),
            "llm": _StandaloneLLM(),
            "tokenizer": SimpleTokenizer(),
        }
