# Semantiscan Prompt Template Guide

> **Applies to:** semantiscan ≥ 0.23.x

## Introduction

Semantiscan's `ask` command uses a Large Language Model (LLM) to generate answers
based on retrieved context from your codebase.  Prompt templates let you control
the exact instructions given to the LLM — the system prompt that sets personality
and constraints, and the user prompt that delivers context + question.

Semantiscan ships **two template subsystems** that coexist:

| Subsystem | Format | Used by | Status |
|-----------|--------|---------|--------|
| **PromptManager** (TOML templates) | `.toml` files with `[prompts]` section | `prompt` CLI group, library API | Current / recommended |
| **Legacy pipeline templates** | Plain `.tmpl` text files | `QueryPipeline` (legacy pipeline) | Maintained for backward compatibility |

Most users should use the **PromptManager** system.  The legacy pipeline
templates are documented in [Appendix A](#appendix-a-legacy-pipeline-templates)
for users of the `QueryPipeline` code path.


## Table of Contents

1. [Template Format (TOML)](#1-template-format-toml)
2. [Built-in Templates](#2-built-in-templates)
3. [Creating Custom Templates](#3-creating-custom-templates)
4. [Template Discovery & Loading Order](#4-template-discovery--loading-order)
5. [Using the PromptManager API](#5-using-the-promptmanager-api)
6. [CLI Commands](#6-cli-commands)
7. [Variable Substitution](#7-variable-substitution)
8. [Validation](#8-validation)
9. [Configuration Integration](#9-configuration-integration)
10. [Advanced: Registering Templates Programmatically](#10-advanced-registering-templates-programmatically)
11. [Appendix A: Legacy Pipeline Templates](#appendix-a-legacy-pipeline-templates)


## 1. Template Format (TOML)

Templates are TOML files.  Each file defines one template with the following
structure:

```toml
[template]
name = "my_template"
description = "What this template does"
version = "1.0"

[template.prompts]
system = """
You are a code analysis assistant.  Answer the question based on
the provided code context.  Be specific, cite file names and line
numbers when relevant.
"""
user = """
Context:
{context}

Question: {question}
"""

[template.defaults]
# Default values for custom placeholders (optional)
```

### Required fields

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | Unique template identifier (also used as the filename stem) |
| `prompts.system` | string | System prompt sent to the LLM |
| `prompts.user` | string | User prompt template — **must** contain `{context}` and `{question}` |

### Optional fields

| Field | Type | Description |
|-------|------|-------------|
| `description` | string | Human-readable description (shown in `prompt list`) |
| `version` | string | Version tag for tracking changes |
| `defaults` | table | Default values for any custom placeholders in the prompts |

### Wrapper format

The `[template]` wrapper is optional.  A bare TOML file without the
`[template]` section is also accepted — keys are read from the top level:

```toml
# Also valid (unwrapped):
name = "quick"
prompts.system = "You are a concise code assistant."
prompts.user = "Context:\n{context}\n\nQuestion: {question}"
```


## 2. Built-in Templates

Semantiscan ships five built-in templates in `semantiscan/prompts/builtins.py`.
These are always available without any file on disk.

| Name | Description | Custom placeholders | Defaults |
|------|-------------|-------------------|----------|
| `default` | General-purpose code Q&A | — | — |
| `code_review` | Structured code review feedback | `{focus_area}`, `{min_severity}` | `focus_area="all"`, `min_severity="info"` |
| `explain` | Code explanation / documentation | — | — |
| `debug` | Debugging assistance | `{error_message}` | `error_message=""` |
| `commit_analysis` | Git commit / PR analysis | — | — |

### Example: `code_review` template

System prompt:

> You are a senior code reviewer. Analyze the code context and provide
> constructive feedback on:
> 1. Correctness and potential bugs
> 2. Performance concerns
> 3. Maintainability and readability
> 4. Security implications

User prompt:

```
Based on the following code context, review and provide feedback.

Context:
{context}

Focus area: {focus_area}
Severity filter: {min_severity}

Provide your review:
```


## 3. Creating Custom Templates

### Via CLI (recommended)

```bash
semantiscan prompt create security_audit --description "Security-focused review"
# ✓ Created template at ~/.config/semantiscan/prompts/security_audit.toml
```

This creates a skeleton TOML file you can edit.

### Manually

Create a `.toml` file in one of the [discovery directories](#4-template-discovery--loading-order):

```toml
# ~/.config/semantiscan/prompts/security_audit.toml
[template]
name = "security_audit"
description = "Security-focused code review"
version = "1.0"

[template.prompts]
system = """
You are a security engineer performing a code audit.
Focus on: injection vulnerabilities, authentication flaws,
data exposure, insecure defaults, and dependency risks.
Classify each finding by severity: CRITICAL, HIGH, MEDIUM, LOW, INFO.
"""

user = """
Code context from repository: {repo_name}

{context}

Security audit query: {question}

Scope: {audit_scope}
Compliance: {compliance_framework}

Provide your findings:
"""

[template.defaults]
audit_scope = "full"
compliance_framework = "OWASP Top 10"
repo_name = "unknown"
```


## 4. Template Discovery & Loading Order

The `PromptManager` loads templates from three sources, in order.  When
names collide, **later sources override earlier ones**:

| Priority | Source | Location |
|----------|--------|----------|
| 1 (lowest) | Built-in templates | `semantiscan/prompts/builtins.py` |
| 2 | User templates | `~/.config/semantiscan/prompts/*.toml` |
| 3 (highest) | Project-local templates | `./prompts/*.toml` (relative to CWD) |

This means you can override a built-in like `default` by placing a
`default.toml` in your project's `prompts/` directory.

Files that fail to parse are logged as warnings and skipped — they do not
block loading of other templates.


## 5. Using the PromptManager API

The library API lives in `semantiscan.prompts`:

```python
from semantiscan.prompts import PromptManager, TemplateError

# Initialize (loads builtins + user + project templates)
pm = PromptManager()

# List available templates
names = pm.list_templates()
# ['code_review', 'commit_analysis', 'debug', 'default', 'explain']

# Check if a template exists
pm.has_template("code_review")  # True

# Get full template dict
tmpl = pm.get_template("code_review")
# {'name': 'code_review', 'description': '...', 'prompts': {...}, 'defaults': {...}, '_source': 'built-in'}

# Render (returns system_prompt, user_prompt tuple)
system, user = pm.render(
    "code_review",
    context="def transfer(amount, to_account): ...",
    question="Are there security issues?",
    extra_vars={"focus_area": "security", "min_severity": "high"},
)

# Inspect variables and defaults
pm.get_variables("debug")    # ['context', 'error_message', 'question']
pm.get_defaults("debug")     # {'error_message': ''}

# Get individual prompt strings
pm.get_system_prompt("default")
pm.get_user_template("default")  # Returns template with {placeholders}
```

### Constructor options

```python
pm = PromptManager(
    user_dir="~/.config/semantiscan/prompts",  # default
    project_dir="./prompts",                    # default: auto-detect from CWD
    load_builtins=True,                         # default: True
)
```

### Loading individual TOML files

```python
pm = PromptManager(load_builtins=False)
name = pm.load_toml_file("/path/to/custom_template.toml")
# Returns the template name; raises TemplateError on invalid files
```


## 6. CLI Commands

The `prompt` command group provides five subcommands for template management.

### `semantiscan prompt list`

List all available templates (built-in + user-defined):

```bash
$ semantiscan prompt list
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ Name             ┃ Description                                ┃ Source               ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ code_review      │ Review code for issues and improvements     │ built-in             │
│ commit_analysis  │ Analyze git commits and changes             │ built-in             │
│ debug            │ Help debug issues in the codebase           │ built-in             │
│ default          │ General-purpose code Q&A                    │ built-in             │
│ explain          │ Explain code structure and purpose          │ built-in             │
│ security_audit   │ Security-focused code review                │ ~/.config/seman...   │
└──────────────────┴────────────────────────────────────────────┴──────────────────────┘
```

Add `--json` for machine-readable output.

### `semantiscan prompt show <name>`

Display full details of a template — system prompt, user prompt, defaults,
and source location:

```bash
semantiscan prompt show code_review
```

Add `--json` for structured output.

### `semantiscan prompt create <name>`

Create a new template skeleton in `~/.config/semantiscan/prompts/`:

```bash
semantiscan prompt create api_docs --description "Generate API documentation"
# ✓ Created template at ~/.config/semantiscan/prompts/api_docs.toml
# Edit the file to customize the system and user prompts.
```

### `semantiscan prompt validate <path>`

Validate a template file for structural correctness:

```bash
$ semantiscan prompt validate ./prompts/my_template.toml
✓ Template 'my_template' is valid
```

Checks performed:

- `name` field present
- `prompts` section with `system` and `user` keys
- `{context}` placeholder present in user prompt
- TOML syntax valid

### `semantiscan prompt test <name> --query <query>`

Dry-run a template with a sample query — renders the prompts with
placeholder context and displays the result.  No LLM call is made.

```bash
semantiscan prompt test code_review --query "Check the auth module"
```

This renders both the system and user prompts into rich panels so you can
verify the output before running a real query.  Default values from the
template are applied; missing custom variables are shown as placeholders
with a warning.


## 7. Variable Substitution

### How it works

The `PromptManager.render()` method performs variable substitution using
Python's `str.format()` with the following merge order:

```
template defaults → extra_vars → mandatory (context, question)
```

Specifically:

1. Start with the template's `defaults` dict
2. Overlay any `extra_vars` passed by the caller
3. Set `context` and `question` (always override everything else)
4. Validate: every `{placeholder}` in both system and user prompts must
   have a corresponding value — missing variables raise `TemplateError`
5. Apply `str.format(**variables)` to both prompts

### Placeholder syntax

Placeholders use Python format string syntax: `{variable_name}`.

Valid names match the regex `[a-zA-Z_][a-zA-Z0-9_]*` — letters, digits, and
underscores, starting with a letter or underscore.

### Mandatory placeholders

Every user prompt template **must** include:

- `{context}` — replaced with the retrieved code context
- `{question}` — replaced with the user's query

### Custom placeholders

Any additional `{placeholder}` in the system or user prompt is a custom
variable.  Provide default values in the `[template.defaults]` section,
or pass them at render time via `extra_vars`.

If a placeholder has no default and no value is provided, rendering raises
`TemplateError` with a descriptive message listing the missing variables.


## 8. Validation

### Programmatic validation

```python
from semantiscan.prompts import PromptManager

pm = PromptManager()
errors = pm.validate_template({
    "name": "test",
    "prompts": {
        "system": "You are helpful.",
        "user": "Answer: {question}",  # Missing {context}!
    },
})
# errors = ["User prompt should contain {context} placeholder"]
```

Returns an empty list if the template is valid.

### Validation checks

| Check | Severity |
|-------|----------|
| Missing `name` field | Error |
| Missing `prompts` section | Error |
| Missing `prompts.system` | Error |
| Missing `prompts.user` | Error |
| `{context}` not in user prompt | Error |
| `{question}` not in user prompt | Error |
| Custom placeholder without default or value | Error (at render time) |


## 9. Configuration Integration

### Unified mode (with llmcore)

When running through llmcore, the legacy pipeline prompt template path is
configured in llmcore's `config.toml`:

```toml
[semantiscan.llm]
default_provider = "anthropic"
prompt_template_path = "prompts/custom_rag.tmpl"   # Legacy pipeline path
```

The `PromptManager` is independent of this setting — it discovers TOML templates
from the filesystem locations described in [Section 4](#4-template-discovery--loading-order).

### Standalone mode

In standalone mode, the same `prompt_template_path` setting lives in
semantiscan's own configuration:

```toml
[llm]
prompt_template_path = "prompts/custom_rag.tmpl"
```

### Environment variable override

```bash
export SEMANTISCAN_PROMPT_TEMPLATE_PATH="/path/to/template.tmpl"
```

### CLI flag override

```bash
semantiscan --prompt-template-path /path/to/template.tmpl ask "Explain this"
```

**Precedence:** CLI flag > environment variable > config file > built-in default.

> **Note:** The `prompt_template_path` setting and environment variable apply
> to the **legacy pipeline** template path.  The `PromptManager` always loads
> from its standard TOML directories regardless of this setting.


## 10. Advanced: Registering Templates Programmatically

You can register templates at runtime without TOML files:

```python
from semantiscan.prompts import PromptManager

pm = PromptManager()

pm.register_template({
    "name": "dynamic_review",
    "description": "Dynamically registered template",
    "version": "1.0",
    "prompts": {
        "system": "You are a code reviewer for {language} projects.",
        "user": "Context:\n{context}\n\nReview: {question}",
    },
    "defaults": {"language": "Python"},
})

system, user = pm.render(
    "dynamic_review",
    context="def foo(): pass",
    question="Any issues?",
    extra_vars={"language": "Rust"},
)
```

### Source tracking

Templates loaded from files have a `_source` key set to the file path.
Built-in templates have `_source = "built-in"`.  Programmatically registered
templates have no `_source` unless you add one.


---


## Appendix A: Legacy Pipeline Templates

The `QueryPipeline` in `semantiscan/pipelines/query.py` uses a separate,
older template system based on plain text `.tmpl` files.  This system is
maintained for backward compatibility with the legacy query pipeline.

### Format

Legacy templates are plain text files (typically `.tmpl`) containing the
full prompt — system instructions, context, and question — in a single
string.  Mandatory placeholders:

- `{context}` — retrieved code chunks
- `{question}` — the user's query (potentially rewritten)

Example (`default_rag.tmpl`):

```text
You are an AI assistant specialized in answering questions about codebases.
Use ONLY the following retrieved context to answer the user's question.
If the answer is not found in the context, state that clearly.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:
```

### Built-in placeholders

The legacy system provides automatic built-in placeholders via
`get_builtin_placeholder_values()` in `semantiscan/pipelines/query_prompts.py`:

| Placeholder | Description |
|-------------|-------------|
| `{current_date}` | Current date (YYYY-MM-DD) |
| `{current_time}` | Current time (HH:MM:SS) |
| `{current_datetime_iso}` | ISO 8601 datetime |
| `{username}` | OS username |
| `{hostname}` | Machine hostname |
| `{cwd}` | Current working directory |
| `{repo_name}` | Repository name (from ingestion metadata) |
| `{git_ref}` | Git reference / commit hash |
| `{query_original}` | Original user query |
| `{query_rewritten}` | Query after LLM rewriting (if enabled) |

### Custom placeholder values

When using the legacy `QueryPipeline` code path, provide custom placeholder
values via CLI options:

- `--values-file <path.toml|path.json>` — load key-value pairs from a file
- `--set <key=value>` — set individual values (overrides `--values-file`)

### Default template search order

If no `prompt_template_path` is configured:

1. `./prompts/default_rag.tmpl` (relative to CWD)
2. `~/.config/semantiscan/prompts/default_rag.tmpl`
3. Built-in default prompt string (hardcoded in `query_prompts.py`)

### Rendering mechanism

The legacy renderer (`render_prompt_template()`) uses direct `str.format()`
substitution with safe placeholder detection.  The substitution order is:

1. Mandatory placeholders (`{context}`, `{question}`)
2. Built-in placeholders (`{current_date}`, `{repo_name}`, etc.)
3. User-provided custom values (from `--set` / `--values-file`)

Missing placeholders raise `ValueError` with a descriptive message listing
all available variables.

### Source files

| File | Purpose |
|------|---------|
| `semantiscan/pipelines/query_prompts.py` | `load_prompt_template()`, `render_prompt_template()`, `get_builtin_placeholder_values()`, default strings |
| `semantiscan/pipelines/query.py` | `QueryPipeline` — loads and renders templates during the `ask` flow |
| `prompts/default.tmpl` | Default RAG template file shipped with semantiscan |


---


## Source Files Reference

| Component | File |
|-----------|------|
| PromptManager (TOML system) | `semantiscan/prompts/manager.py` |
| Built-in template definitions | `semantiscan/prompts/builtins.py` |
| Package exports | `semantiscan/prompts/__init__.py` |
| CLI `prompt` commands | `semantiscan/cli/commands/prompt.py` |
| Legacy pipeline templates | `semantiscan/pipelines/query_prompts.py` |
| Legacy query pipeline | `semantiscan/pipelines/query.py` |
| Default `.tmpl` file | `prompts/default.tmpl` |
