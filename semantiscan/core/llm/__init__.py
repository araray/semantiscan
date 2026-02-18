# semantiscan/core/llm/__init__.py
"""
Core LLM abstractions for semantiscan.

.. note:: **Intentionally empty package.**

   All LLM operations in semantiscan route through **llmcore** via
   the adapter layer (``semantiscan.adapters.llmcore_adapter`` and
   ``semantiscan.adapters.llm``).  This package is reserved for
   future semantiscan-specific LLM utilities that don't belong in
   llmcore itself, such as:

   - Prompt template rendering engines
   - LLM-as-judge evaluation helpers
   - Commit/diff analysis pipelines
   - Query rewriting and decomposition logic

   If you need LLM access today, use the adapter layer::

       from semantiscan.adapters.llm import LLMAdapterProtocol

References:
    - SEMANTISCAN_SPECIFICATION.md §49–51 (llmcore Integration)
"""
