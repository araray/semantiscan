# Changelog

All notable changes to Semantiscan are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.39.37] — 2026-12-21

### Added

- Install `semantiscan[cpp]` to include the C++ grammar. Inspect both quoted and angle-bracket C++ include sites, with source positions. Existing quoted-header lookup keeps its original scope.
- Use `memory_lexical_match` to inspect the normalized words behind a local memory score. `memory_lexical_score` still returns a float.

### Fixed

- Count headers and separators in the rendered retrieval context before synthesis. A strict budget now applies to the text the model will receive.

## [0.39.36] — Requires namandu-confy and namandu-llmcore

### Changed
- The two libraries semantiscan depends on are required by the names they
  are published under on PyPI: `namandu-confy>=0.4.4` and
  `namandu-llmcore>=0.54.0`. The PyPI projects named `confy` and `llmcore`
  belong to other authors, so `confy>=0.4.2` and `llmcore>=0.49.14` could not
  be resolved from PyPI. Imports are unchanged (`import confy`,
  `import llmcore`).
- An environment that has the two libraries under their old distribution
  names needs `pip uninstall llmcore confy grimoire` before upgrading:
  pip treats the old and the new name as different projects that hold the
  same files.
- Messages that tell the user to install llmcore name `namandu-llmcore`.

## [Unreleased] — Release Gate Verification

### Added — Bound mutable vector API (0.39.35)
- `SemantiscanAPI.add_texts`, `get_vectors` and `delete_vectors` expose bound
  adapters without callers reaching into private storage/embedder fields.
  Input and embedding validation precede writes; filter deletion requires an
  explicit backend capability and unsupported deletion raises rather than
  returning a misleading zero. These are mutable vector operations, not an
  authoritative memory or exact-generation guarantee.
- `vector_capabilities` preserves unknown persistence; the standalone memory
  backend declares ephemeral storage. Bound collection deletion accepts `force`.

### Added — Exact-generation indexing
- Added `ExactIndexChunk`, `ExactIndexGeneration`, `ExactIndexReceipt`, and
  `index_exact_generation()` for provenance-sensitive callers that own their
  source retention and chunking.
- Exact generations use deterministic manifests, stable IDs, bounded portable
  metadata, collection-bound embedding dimension and finite-vector checks,
  pre-write generation race checks, per-chunk digests, and complete
  ID/document/metadata read-back verification.
- `SemantiscanAPI.index_exact_generation()` exposes the same contract through
  the class facade. Receipts explicitly declare an API-custody seal and do not
  overstate mutable ChromaDB or pgvector collections as backend-immutable.
- Added the exact-generation indexing guide and focused mutation, retry,
  concurrency, validation, and facade tests.

### Added — Release Gate Tests (v0.39.26)
- **G-05 CLI completeness**: 100 tests verifying all 15 top-level commands,
  30+ subcommands, --help output, exit codes (§145.2), global flags, and
  description quality. All commands documented and functional.
- **G-10 Security**: 8 AST-based security scan tests checking for eval/exec
  on user input, hardcoded credentials (API keys, passwords), shell=True
  subprocess calls, pickle deserialization, os.system(), and SQL injection.
  Zero violations found. Bandit scan confirms: 0 HIGH, 32 MEDIUM (all false
  positives — class-constant table names in parameterized SQL), 16 LOW
  (accepted patterns: empty ArangoDB default password, git subprocess calls).
- **G-11 MCP functional**: 14 tests verifying SemantiScanMCP server builds,
  all 14+ tools registered (search, ask, get_context, get_chunk_details,
  memory_recall/store/link/forget, get_entity_facts, insert_metadata_patch,
  graph_traverse, list_collections, server_health), conditional tool
  registration (memory/graph tools skipped when services unavailable),
  MCPNotAvailableError on missing mcp package, custom server name, and
  transport validation.
- **G-12 Memory functional**: 11 E2E tests using real SqliteMetaStore +
  InMemoryVectorStore + SimpleEmbedder (no mocks for core service). Covers:
  remember→recall→forget cycle, dedup via content hash, importance filtering,
  tag-based storage, multi-memory search ranking, health check, hard forget,
  empty store search, nonexistent entity forget.

### Fixed
- Memory persistence now round-trips tenant/workspace scope, summaries,
  evidence, visibility, update timestamps, and custom metadata through the
  existing generic MetaStore facts. Content-hash deduplication and both vector
  and MetaStore fallback search now enforce tenant/workspace isolation.
- `RetrievalBatch.total_found` now reports at least the returned result count
  for ordinary, cached, and CRAG-fallback retrieval. Previously the API could
  return non-empty results with `total_found=0`, producing a contradictory
  provenance receipt for strict callers.
- Stale docstrings in `retrieval/crag.py`: `assess_retrieval_confidence()`
  and `detect_knowledge_gap()` docstrings updated to reflect that they ARE
  now wired into the pipeline (no longer "v1.0 stub" since Phase 1 wired
  them into `api.retrieve()`).

## [Unreleased] — Audit Compliance Fixes

### Fixed — S9 (Code Quality Cleanup)
- **P2-2**: Removed last legacy `typing.Optional` import in
  `models/chunks.py`. Added `from __future__ import annotations` and
  modernised `Optional["HierarchicalChunk"]` to `HierarchicalChunk | None`.
- **Pydantic deprecation**: Replaced class-based `Config` inner class in
  `models/queries.py` (`RetrievedChunk`) with `model_config = ConfigDict(…)`,
  eliminating the `PydanticDeprecatedSince20` runtime warning.

### Fixed — P0 (Release Blockers)
- **P0-1**: `apply_temporal_filter()` was a complete no-op — both branches
  appended to `filtered`, `excluded` counter never incremented. Now correctly
  distinguishes expired entities (excluded) from untracked entities
  (conservatively included). (§40.2 T axis)
- **P0-2**: Added 15 missing exception classes per §212.1-212.3:
  `MetadataStoreError`, `EntityNotFoundError`, `NamespaceConflictError`,
  `MigrationError`, `CognitiveMemoryError`, `MemoryCapacityError`,
  `ConsolidationError`, `GraphError`, `GraphConnectionError`,
  `CyclicDependencyError`, `MCPError`, `MCPToolExecutionError`,
  `MCPTransportError`, `EvaluationError`, `GitIngestionError`.

### Fixed — P1 (High Priority)
- **P1-2**: Implemented CLI exit code mapping (§212.5) via
  `cli/error_handler.py`. 12 distinct exit codes mapped to exception
  types. Central error handler wired into `main()`.
- **P1-6**: Fixed stale `__version__` fallback from `"0.32.0"` to
  `"0.39.15"` matching `pyproject.toml`.
- **P1-7**: Added `MCPToolExecutionError` exception class (the exception
  form specified in §212.1, distinct from the existing `MCPToolError`
  dataclass used for MCP protocol payloads).
- **P1-13/P1-14**: Synced configuration across all three tiers:
  - `DEFAULT_CONFIG` in `loader.py`: added `[memory]`, `[mcp]`,
    `[evaluation]`, `[observability]`, `[enrichment]`, `[sota]` sections;
    completed `[metastore]` (3 missing keys) and `[graph]` (3 sub-trees).
  - `AppConfig` Pydantic models: added `MCPConfig`, `EvaluationConfig`,
    `EnrichmentAppConfig`, `SOTAPipelineConfig` and wired into `AppConfig`.
  - `default_config.toml`: fully regenerated from `DEFAULT_CONFIG` (272
    lines, 21 sections). TOML coverage improved from ~58% to ~95% of
    spec-defined keys.

### Added — Tests
- `test_exception_hierarchy.py` — 47 tests covering hierarchy,
  error codes, serialization, and re-exports for all 30 exception classes.
- `test_cli_error_handler.py` — 16 tests covering exit code mapping
  for all exception types and both output modes (plain/JSON).
- `test_config_models_new.py` — 22 tests covering new config models,
  AppConfig integration, and DEFAULT_CONFIG coverage.
- `test_temporal_filter_fix.py` — 8 focused tests for the corrected
  temporal filter behavior (valid/expired/untracked/mixed/error cases).
- `test_sota_pipeline.py` — 1 new test (`test_excludes_expired_entity`)
  for entity expiration.

### Added — Documentation
- `CHANGELOG.md` — this file (§206.1 gate requirement).

### Changed
- Test baseline: 3260 → 3366 (+106 tests, +1 test for temporal exclusion)

### Fixed — P2 (Audit Session 6)
- **P2-7**: `apply_auth_filter` now supports configurable fail-open/fail-closed
  mode via `fail_closed` parameter. Fail-closed mode excludes results when ACL
  checks error (strict security). Emits observability event on ACL errors.
  Wired through `SOTAConfig.auth_fail_closed` and `SOTAPipelineConfig`.
- **P2-1**: Standardized CLI error handling in `memory.py` — replaced
  `sys.exit(1)` with `raise SystemExit(1)` (consistent with `meta.py`).
  Removed unused `import sys`.
- **P2-2**: Removed unused legacy `typing.Dict` and `typing.Optional` imports
  from `retrieval/__init__.py`.
- **P2-14**: Feature flags verified — all Phase 7+ capabilities have
  `enabled=False` defaults: `graph.enabled`, `sota.enabled`, `mcp.enabled`,
  `memory.enabled`, `graph.communities.enabled`, `observability.otel_export_enabled`.

### Added — Config (Audit Session 6)
- `GraphExpansionAppConfig` Pydantic model (§74.3) — mirrors standalone
  `GraphExpansionConfig` dataclass. Nested under `GraphConfig.expansion`.
- `graph.expansion` section in `DEFAULT_CONFIG` (7 keys: `max_seed_chunks`,
  `max_depth`, `max_graph_results`, `edge_types`, `direction`,
  `graph_score_decay`, `min_confidence`).
- `[graph.expansion]` section in `config/default_config.toml`.
- `sota.auth_fail_closed` in `DEFAULT_CONFIG`, `SOTAPipelineConfig`,
  and `config/default_config.toml`.

### Added — CI (Audit Session 6)
- `.github/workflows/ci.yml` — per-PR pipeline: lint, security scan,
  test + coverage (§209.2).
- `.github/workflows/nightly.yml` — nightly full test matrix including
  PostgreSQL/pgvector backend parity + phase gate check (§209.3).

### Added — Tests (Audit Session 6)
- `test_audit_session6.py` — 41 tests covering all S6 fixes:
  fail-closed auth filter (8), SOTAConfig wiring (5),
  GraphExpansionAppConfig (5), DEFAULT_CONFIG completeness (4),
  feature flags (7), CLI standardization (3), typing imports (1),
  CI definitions (5), reference TOML (3).

Test baseline: 3841 → 3882 (+41 tests)
Coverage: 80.0% (G-02 maintained)

### Fixed — P1 (Audit Session 7)
- **P1-8**: Added CRAG architectural hooks per §176.2:
  - §176.2.1: `_assess_retrieval_confidence()` function in `api.py`,
    writes `retrieval_confidence` signal to `RetrievalBatch.metadata`.
  - §176.2.2: Documented belief revision hook in both `SqliteMetaStore`
    and `PostgresMetaStore` `apply_patch()` methods.
  - §176.2.3: Event hooks already present via `EventType.PIPELINE_COMPLETE`.

### Fixed — Config (Audit Session 7)
- **Config Bug 4**: Added `commit_llm_prompt_template` to DEFAULT_CONFIG's
  `ingestion.git` section (was in Pydantic model + TOML but missing from
  DEFAULT_CONFIG dict, breaking the config chain).

### Fixed — CI (Audit Session 7)
- **P2-12**: Recreated `.github/workflows/ci.yml` and `nightly.yml` (files
  were lost in tarball packaging). CI includes lint (ruff), security (bandit),
  test + coverage. Nightly includes PostgreSQL parity and phase gate.

### Added — Tests (Audit Session 7)
- `test_audit_session7.py` — 26 tests across 5 test classes:
  CRAG confidence hook (8), CRAG belief revision hook (2),
  Config Bug 4 fix (2), audit regression guards (11),
  CI workflow content (3).

Test baseline: 3882 → 3908 (+26 tests)
Coverage: 80.0% (G-02 maintained)


## [0.39.15] — 2026-03-06

### Summary
Phase 13 (SOTA pipeline orchestrator) complete. Phases 1-13 implemented.

- Test baseline: 3260 passed, 73 skipped
- Coverage: 73.2% (G-02 threshold: ≥80%)
- Source modules: 171, Test modules: 159
- ~55K LoC source, ~55K LoC tests


## [0.39.14] — Phase 12 (Enrichment → Ingestion Integration)

Phase 12 complete. CLI enrichment subcommands, background polling loop.


## [0.39.0] — Phase 7C (Cognitive Memory)

Four-tier memory architecture, MemoryService, sleep-time consolidation (decay only).

---

*Earlier releases not tracked in this changelog.*
