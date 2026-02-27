# semantiscan/prompts/manager.py
"""
PromptManager: Template lifecycle management for semantiscan.

Provides:
    - Unified template registry (built-ins + user-defined + project-local)
    - TOML-based template loading
    - Variable substitution with defaults and validation
    - Template listing, retrieval, and rendering

Search order for templates:
    1. Built-in templates (``builtins.py``)
    2. User templates (``~/.config/semantiscan/prompts/*.toml``)
    3. Project templates (``./prompts/*.toml``)

Later sources override earlier ones when names collide.

References:
    - SEMANTISCAN_SPECIFICATION.md Section 39
"""

from __future__ import annotations

import logging
import os
import re
import socket
from datetime import datetime
from pathlib import Path
from typing import Any

from .builtins import BUILTIN_TEMPLATES

logger = logging.getLogger(__name__)

# Default directory for user-defined templates
_USER_PROMPT_DIR = Path(os.path.expanduser("~/.config/semantiscan/prompts"))

# Regex for valid placeholder names inside ``{...}``
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

# Template schema version — used to warn on incompatible templates.
CURRENT_TEMPLATE_SCHEMA_VERSION = "1.0"


def get_builtin_vars(run_metadata: dict[str, Any] | None = None) -> dict[str, str]:
    """Generate values for built-in placeholders injected automatically.

    Built-in variables are always available during template rendering.
    They provide runtime context (date, user, environment) and optional
    query/git metadata when supplied via *run_metadata*.

    Built-in variables can be overridden by template defaults or
    explicit ``extra_vars`` passed to :meth:`PromptManager.render`.

    Args:
        run_metadata: Optional dict with runtime info such as
            ``repo_name``, ``git_ref``, ``query_original``,
            ``query_rewritten``.

    Returns:
        Dict mapping placeholder names to their string values.
    """
    now = datetime.now()
    meta = run_metadata or {}

    repo_name = meta.get("repo_name")
    git_ref = meta.get("git_ref")
    query_original = meta.get("query_original", "")
    query_rewritten = meta.get("query_rewritten", query_original)

    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_time": now.strftime("%H:%M:%S"),
        "current_datetime_iso": now.isoformat(),
        "username": os.getenv("USER") or os.getenv("USERNAME") or "unknown",
        "hostname": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "repo_name": repo_name if repo_name else "[Not Applicable]",
        "git_ref": git_ref if git_ref else "[Not Applicable]",
        "query_original": query_original,
        "query_rewritten": query_rewritten,
    }


def _safe_substitute(template: str, variables: dict[str, str]) -> str:
    """Substitute ``{name}`` placeholders using str.replace().

    Unlike :meth:`str.format`, this is safe when variable *values*
    contain literal ``{`` or ``}`` characters — which is common when
    code snippets are injected as context.

    Only placeholders matching ``{identifier}`` are substituted.
    Unmatched placeholders are left as-is.

    Args:
        template: Template string with ``{name}`` placeholders.
        variables: Mapping of placeholder names to values.

    Returns:
        Rendered string.
    """
    result = template
    for key, value in variables.items():
        result = result.replace(f"{{{key}}}", str(value))
    return result


class TemplateError(Exception):
    """Raised when a template cannot be loaded or rendered."""


class PromptManager:
    """Manage prompt templates from all sources.

    Args:
        user_dir: Path to user template directory.  ``None`` uses the
            default ``~/.config/semantiscan/prompts``.
        project_dir: Path to a project-local ``prompts/`` directory.
            ``None`` disables project-local scanning.
        load_builtins: If ``True`` (default), built-in templates are
            pre-loaded at construction time.

    Example::

        pm = PromptManager()
        names = pm.list_templates()           # ["default", "code_review", ...]
        tmpl = pm.get_template("code_review")
        rendered = pm.render(
            "code_review",
            context="def foo(): ...",
            question="Is this correct?",
        )
    """

    def __init__(
        self,
        user_dir: Path | str | None = None,
        project_dir: Path | str | None = None,
        load_builtins: bool = True,
    ) -> None:
        self._templates: dict[str, dict[str, Any]] = {}

        # Env var override: SEMANTISCAN_PROMPT_DIR → user template directory
        env_prompt_dir = os.environ.get("SEMANTISCAN_PROMPT_DIR")
        if user_dir:
            self._user_dir = Path(user_dir)
        elif env_prompt_dir:
            self._user_dir = Path(env_prompt_dir)
            logger.debug("Using prompt dir from SEMANTISCAN_PROMPT_DIR: %s", env_prompt_dir)
        else:
            self._user_dir = _USER_PROMPT_DIR

        self._project_dir = Path(project_dir) if project_dir else None

        if load_builtins:
            self._load_builtins()
        self._load_user_templates()
        self._load_project_templates()

        # Env var: SEMANTISCAN_PROMPT_TEMPLATE_PATH → load a specific template file
        env_template_path = os.environ.get("SEMANTISCAN_PROMPT_TEMPLATE_PATH")
        if env_template_path:
            path = Path(env_template_path)
            if path.is_file():
                try:
                    self.load_toml_file(path)
                    logger.debug(
                        "Loaded template from SEMANTISCAN_PROMPT_TEMPLATE_PATH: %s",
                        env_template_path,
                    )
                except TemplateError as e:
                    logger.warning(
                        "Failed to load SEMANTISCAN_PROMPT_TEMPLATE_PATH=%s: %s",
                        env_template_path,
                        e,
                    )
            else:
                logger.warning(
                    "SEMANTISCAN_PROMPT_TEMPLATE_PATH does not exist: %s",
                    env_template_path,
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_templates(self) -> list[str]:
        """Return sorted list of all available template names."""
        return sorted(self._templates)

    def get_template(self, name: str) -> dict[str, Any]:
        """Get a template by name.

        Args:
            name: Template name (e.g. ``"default"``).

        Returns:
            Template dict with keys: name, description, version,
            prompts (system, user), defaults, and optionally _source.

        Raises:
            TemplateError: If the template is not found.
        """
        if name not in self._templates:
            available = ", ".join(self.list_templates())
            raise TemplateError(f"Template '{name}' not found. Available: {available}")
        return self._templates[name]

    def has_template(self, name: str) -> bool:
        """Check whether a template name is registered."""
        return name in self._templates

    def render(
        self,
        name: str,
        *,
        context: str,
        question: str,
        extra_vars: dict[str, str] | None = None,
        run_metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Render a template's system and user prompts.

        Mandatory placeholders ``{context}`` and ``{question}`` are
        always provided.  Built-in runtime variables (date, user, host,
        etc.) are injected automatically.  Template-level ``defaults``
        fill any remaining placeholders unless overridden by *extra_vars*.

        If the template specifies ``extends``, parent prompts and defaults
        are inherited (see :meth:`_resolve_template`).

        Variable precedence (lowest → highest):
            built-in vars → template defaults → extra_vars → mandatory (context, question)

        Args:
            name: Template name.
            context: Retrieved context string.
            question: User's question.
            extra_vars: Optional additional variable values.
            run_metadata: Optional runtime metadata for built-in
                variable injection (repo_name, git_ref, query info).

        Returns:
            ``(system_prompt, user_prompt)`` tuple.

        Raises:
            TemplateError: If the template or required variables are missing.
        """
        tmpl = self._resolve_template(name)
        prompts = tmpl.get("prompts", {})
        defaults = tmpl.get("defaults", {})

        system_prompt = prompts.get("system", "")
        user_template = prompts.get("user", "")

        # Build variable map: built-ins → defaults → extra_vars → mandatory
        variables: dict[str, str] = {}
        variables.update(get_builtin_vars(run_metadata))
        variables.update(defaults)
        if extra_vars:
            variables.update(extra_vars)
        variables["context"] = context
        variables["question"] = question

        # Validate placeholders
        user_placeholders = set(_PLACEHOLDER_RE.findall(user_template))
        system_placeholders = set(_PLACEHOLDER_RE.findall(system_prompt))
        all_placeholders = user_placeholders | system_placeholders
        missing = all_placeholders - set(variables)
        if missing:
            raise TemplateError(
                f"Template '{name}' has unresolved placeholders: "
                f"{', '.join(sorted(missing))}. "
                f"Provide them via extra_vars."
            )

        # Use safe substitution to handle { and } in code context
        rendered_system = _safe_substitute(system_prompt, variables)
        rendered_user = _safe_substitute(user_template, variables)

        return rendered_system, rendered_user

    # ------------------------------------------------------------------
    # Template inheritance (Phase 4)
    # ------------------------------------------------------------------

    _MAX_INHERITANCE_DEPTH = 3

    def _resolve_template(self, name: str, *, _depth: int = 0) -> dict[str, Any]:
        """Resolve a template with inheritance via the ``extends`` key.

        When a template specifies ``extends: "parent_name"``, the parent
        is loaded and its prompts/defaults are merged with the child:

        - ``prompts.system``: child wins if defined, else inherits parent.
        - ``prompts.user``: child wins if defined, else inherits parent.
        - ``defaults``: parent defaults are merged, child overrides.

        Maximum depth: 3 levels (prevents circular references).

        Args:
            name: Template name to resolve.
            _depth: Internal recursion counter.

        Returns:
            Fully resolved template dict with merged prompts and defaults.

        Raises:
            TemplateError: If template not found or inheritance cycle/depth exceeded.
        """
        tmpl = self.get_template(name)
        parent_name = tmpl.get("extends")
        if not parent_name:
            return tmpl

        if _depth >= self._MAX_INHERITANCE_DEPTH:
            logger.warning(
                "Template inheritance depth exceeded (%d) for '%s'; ignoring further 'extends'.",
                _depth,
                name,
            )
            return tmpl

        if parent_name == name:
            raise TemplateError(f"Template '{name}' extends itself (circular inheritance).")

        if not self.has_template(parent_name):
            raise TemplateError(
                f"Template '{name}' extends '{parent_name}', but '{parent_name}' is not registered."
            )

        parent = self._resolve_template(parent_name, _depth=_depth + 1)

        # Merge: parent provides base, child overrides
        merged_prompts: dict[str, str] = {}
        parent_prompts = parent.get("prompts", {})
        child_prompts = tmpl.get("prompts", {})
        for key in ("system", "user"):
            child_val = child_prompts.get(key)
            if child_val:
                merged_prompts[key] = child_val
            elif key in parent_prompts:
                merged_prompts[key] = parent_prompts[key]

        merged_defaults: dict[str, str] = {}
        merged_defaults.update(parent.get("defaults", {}))
        merged_defaults.update(tmpl.get("defaults", {}))

        # Build resolved template (preserve all other keys from child)
        resolved = dict(tmpl)
        resolved["prompts"] = merged_prompts
        resolved["defaults"] = merged_defaults
        return resolved

    def get_system_prompt(self, name: str) -> str:
        """Get only the system prompt for a template.

        Args:
            name: Template name.

        Returns:
            System prompt string (may be empty).
        """
        tmpl = self.get_template(name)
        return tmpl.get("prompts", {}).get("system", "")

    def get_user_template(self, name: str) -> str:
        """Get only the user prompt template for a template.

        Args:
            name: Template name.

        Returns:
            User prompt template string (with ``{placeholders}``).
        """
        tmpl = self.get_template(name)
        return tmpl.get("prompts", {}).get("user", "")

    def get_variables(self, name: str) -> list[str]:
        """Get all placeholder variable names for a template.

        Args:
            name: Template name.

        Returns:
            Sorted list of variable names found in both system
            and user prompts.
        """
        tmpl = self.get_template(name)
        prompts = tmpl.get("prompts", {})
        sys_vars = set(_PLACEHOLDER_RE.findall(prompts.get("system", "")))
        usr_vars = set(_PLACEHOLDER_RE.findall(prompts.get("user", "")))
        return sorted(sys_vars | usr_vars)

    def get_defaults(self, name: str) -> dict[str, str]:
        """Get default variable values for a template.

        Args:
            name: Template name.

        Returns:
            Dict mapping variable names to default values.
        """
        tmpl = self.get_template(name)
        return dict(tmpl.get("defaults", {}))

    def register_template(self, template: dict[str, Any]) -> None:
        """Register a template dict directly.

        Args:
            template: Template dict with at least ``name`` and
                ``prompts`` keys.

        Raises:
            TemplateError: If template is missing required fields.
        """
        name = template.get("name")
        if not name:
            raise TemplateError("Template must have a 'name' field")
        if "prompts" not in template:
            raise TemplateError(f"Template '{name}' must have a 'prompts' section")

        # Template schema version check (Phase 4)
        tmpl_version = template.get("version")
        if tmpl_version:
            try:
                tmpl_major = str(tmpl_version).split(".")[0]
                current_major = CURRENT_TEMPLATE_SCHEMA_VERSION.split(".")[0]
                if tmpl_major != current_major:
                    logger.warning(
                        "Template '%s' uses schema v%s, current is v%s. "
                        "Some features may not work.",
                        name,
                        tmpl_version,
                        CURRENT_TEMPLATE_SCHEMA_VERSION,
                    )
            except (ValueError, IndexError):
                logger.debug("Template '%s' has unparseable version: %s", name, tmpl_version)

        self._templates[name] = template

    def validate_template(self, template: dict[str, Any]) -> list[str]:
        """Validate a template dict and return a list of errors.

        Args:
            template: Template dict to validate.

        Returns:
            List of error strings. Empty list means valid.
        """
        errors: list[str] = []
        if "name" not in template:
            errors.append("Missing 'name' field")
        if "prompts" not in template:
            errors.append("Missing 'prompts' section")
        else:
            prompts = template["prompts"]
            if "system" not in prompts:
                errors.append("Missing 'prompts.system'")
            if "user" not in prompts:
                errors.append("Missing 'prompts.user'")
            else:
                user = prompts["user"]
                if "{context}" not in user:
                    errors.append("User prompt should contain {context} placeholder")
                if "{question}" not in user:
                    errors.append("User prompt should contain {question} placeholder")
        return errors

    def load_toml_file(self, filepath: Path | str) -> str:
        """Load a TOML template file and register it.

        Args:
            filepath: Path to the ``.toml`` template file.

        Returns:
            The template name.

        Raises:
            TemplateError: If the file cannot be loaded or is invalid.
        """
        filepath = Path(filepath)
        try:
            import toml as toml_lib

            with open(filepath, encoding="utf-8") as f:
                data = toml_lib.load(f)
        except ImportError:
            raise TemplateError("TOML support requires the 'toml' package: pip install toml")
        except Exception as e:
            raise TemplateError(f"Failed to load template from {filepath}: {e}") from e

        # Support both top-level and [template]-wrapped formats
        tmpl = data.get("template", data)
        tmpl.setdefault("name", filepath.stem)
        tmpl["_source"] = str(filepath)

        errors = self.validate_template(tmpl)
        if errors:
            raise TemplateError(f"Invalid template '{filepath}': {'; '.join(errors)}")

        self.register_template(tmpl)
        return tmpl["name"]

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load_builtins(self) -> None:
        """Load built-in templates from ``builtins.py``."""
        for name, tmpl in BUILTIN_TEMPLATES.items():
            self._templates[name] = {**tmpl, "_source": "built-in"}

    def _load_user_templates(self) -> None:
        """Load user templates from ``~/.config/semantiscan/prompts/``."""
        self._load_toml_dir(self._user_dir)

    def _load_project_templates(self) -> None:
        """Load project-local templates from ``./prompts/``."""
        if self._project_dir is None:
            # Auto-detect: check CWD/prompts
            candidate = Path.cwd() / "prompts"
            if candidate.is_dir():
                self._load_toml_dir(candidate)
        elif self._project_dir.is_dir():
            self._load_toml_dir(self._project_dir)

    def _load_toml_dir(self, directory: Path) -> None:
        """Load all ``*.toml`` files from a directory."""
        if not directory.is_dir():
            return
        for filepath in sorted(directory.glob("*.toml")):
            try:
                self.load_toml_file(filepath)
            except TemplateError as e:
                logger.warning("Skipping template %s: %s", filepath, e)
            except Exception as e:
                logger.debug("Failed to load template %s: %s", filepath, e)
