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
from pathlib import Path
from typing import Any

from .builtins import BUILTIN_TEMPLATES

logger = logging.getLogger(__name__)

# Default directory for user-defined templates
_USER_PROMPT_DIR = Path(os.path.expanduser("~/.config/semantiscan/prompts"))

# Regex for valid placeholder names inside ``{...}``
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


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
        self._user_dir = Path(user_dir) if user_dir else _USER_PROMPT_DIR
        self._project_dir = Path(project_dir) if project_dir else None

        if load_builtins:
            self._load_builtins()
        self._load_user_templates()
        self._load_project_templates()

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
    ) -> tuple[str, str]:
        """Render a template's system and user prompts.

        Mandatory placeholders ``{context}`` and ``{question}`` are
        always provided.  Template-level ``defaults`` fill any remaining
        placeholders unless overridden by *extra_vars*.

        Args:
            name: Template name.
            context: Retrieved context string.
            question: User's question.
            extra_vars: Optional additional variable values.

        Returns:
            ``(system_prompt, user_prompt)`` tuple.

        Raises:
            TemplateError: If the template or required variables are missing.
        """
        tmpl = self.get_template(name)
        prompts = tmpl.get("prompts", {})
        defaults = tmpl.get("defaults", {})

        system_prompt = prompts.get("system", "")
        user_template = prompts.get("user", "")

        # Build variable map: defaults → extra_vars → mandatory
        variables: dict[str, str] = dict(defaults)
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

        rendered_system = system_prompt.format(**variables)
        rendered_user = user_template.format(**variables)

        return rendered_system, rendered_user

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
