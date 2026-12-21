# Semantiscan 0.39.37

[Project tour](https://x-y.dev/projects/semantiscan/) · [First query](https://x-y.dev/projects/semantiscan/start/) · [Changelog](CHANGELOG.md)

## Inspect a C++ include

The optional `cpp` extra installs the C++ grammar. Use `extract_cpp_includes`
to see literal headers in source order, with one-based line spans, the
delimiter form and a flag for conditional branches. The narrower
`extract_cpp_local_includes` still selects quoted headers only. These
functions read directives without evaluating the preprocessor or resolving
a file on disk.

## Explain a lexical match

`memory_lexical_match` returns both the numeric score and the set of
normalized query words found in the record body or summary.
`memory_lexical_score` remains available for callers that only need a number.

## Fit the context before synthesis

Strict context selection counts the assembled text, including source
headers and separators. An oversized candidate can be skipped while a later
shorter one still fits. Check the selected sources when comparing output
against an earlier build.

---

# Semantiscan Release Notes - June 2026 Retrieval Provenance Release

Prepared for merging `av/improvements_june-2026` into `main`.

Baseline: changes since merge base `36418428409f` with `origin/main`.

## Release Story

This release sharpens Semantiscan's role as the ecosystem retrieval layer. It adds citation provenance that survives through query shims and hybrid graph fusion, routes token estimates through LLMCore, and expands graph retrieval into filtered, multi-round context exploration.

## Highlights

- Adds typed citation provenance across retrieval models, metastore-backed citations, and query formatting.
- Preserves citation sources through query shims, hybrid graph fusion, and Semantiscan-to-Wairu memory flows.
- Enforces external LLMCore calls in RAG paths and delegates token-count fallback behavior to LLMCore.
- Adds retrieval warm-up lifecycle hooks for embedding and retrieval managers.
- Fixes `top_k` propagation in the RAG shim.
- Preserves temporal graph scope during retrieval expansion.
- Adds graph expansion rule filters and multi-round graph expansion.
- Preserves hybrid graph-fusion source attribution.
- Generates evaluation benchmarks from the knowledge graph.
- Adds ecosystem federation adapters and MetaStore event export.

## Developer Impact

Retrieval consumers can now treat citations as structured provenance rather than presentation-only text. This improves downstream auditability for Wairu sessions, LLMCore context diagnostics, and any UI that needs to explain where a response came from.

The LLM adapter path is cleaner: token estimates and native fallback behavior are centralized through LLMCore, while external RAG contracts are enforced in integration tests.

## Operator Impact

Operators get better event export from the MetaStore and warmer startup paths for retrieval-heavy deployments. Graph retrieval is more controllable because expansion can be filtered, repeated across rounds, and traced back to source records.

## Compatibility Notes

- Citation models are richer and may expose additional provenance fields to callers.
- Retrieval settings now include graph expansion controls and warm-up behavior.
- Token estimation depends on the LLMCore token-counter contract where provider-native counts are unavailable.

## Validation Focus

Reviewers should focus on:

- Citation provenance preservation from storage through formatted query results.
- Graph expansion scope, filters, and multi-round behavior.
- External LLMCore RAG contract tests.
- MetaStore federation export behavior.
- Knowledge-graph benchmark generation.

## By the Numbers

- 17 commits since the merge base.
- 62 files changed.
- 3,093 insertions and 667 deletions before this release-note commit.

## Representative Commits

- `0b7dcb6` and `d79311e` - add and enrich typed citation provenance.
- `c3f53cd`, `139c2d9`, and `9441f8a` - route RAG/token behavior through LLMCore.
- `7d7ccef`, `48ccbbc`, and `b6552d8` - harden graph expansion.
- `d58f323` - preserve hybrid graph fusion sources.
- `336081a` - generate knowledge-graph synthetic benchmarks.
- `1d4a998` and `827f601` - add federation adapters and MetaStore export.
