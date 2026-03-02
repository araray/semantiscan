# semantiscan/metastore/migrator.py
"""
MetaStore schema migration runner.

Discovers migration modules in ``semantiscan/metastore/migrations/``,
computes pending migrations, and applies them transactionally in order.

The runner uses a ``meta_schema_version`` table (§67.2) to track the
current schema version on both SQLite and PostgreSQL backends.

References:
    - Spec §67: Schema Lifecycle & Migrations
    - Spec §67.2: Schema Version Table
    - Spec §67.3: Migration File Structure
    - Spec §67.4: Migration Runner
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass
from typing import Any, Protocol

from .dialect import SqlDialect

logger = logging.getLogger(__name__)


# =============================================================================
# DRIVER PROTOCOL — minimal DB execution interface
# =============================================================================


class MigrationDriver(Protocol):
    """Minimal interface the migrator needs from the DB driver."""

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None: ...
    async def execute_script(self, sql: str) -> None: ...
    async def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None: ...
    async def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]: ...


# =============================================================================
# MIGRATION MODULE DESCRIPTOR
# =============================================================================


@dataclass
class MigrationModule:
    """Parsed migration module descriptor."""

    version: int
    description: str
    sqlite_up: str
    postgres_up: str
    sqlite_down: str
    postgres_down: str
    module_name: str


# =============================================================================
# SCHEMA VERSION TABLE DDL
# =============================================================================

_SCHEMA_VERSION_DDL = """
CREATE TABLE IF NOT EXISTS meta_schema_version (
    version      INTEGER NOT NULL,
    applied_at   TEXT NOT NULL,
    description  TEXT
);
"""

_SCHEMA_VERSION_SEED = """
INSERT INTO meta_schema_version (version, applied_at, description)
SELECT 0, datetime('now'), 'initial'
WHERE NOT EXISTS (SELECT 1 FROM meta_schema_version);
"""

_SCHEMA_VERSION_SEED_PG = """
INSERT INTO meta_schema_version (version, applied_at, description)
SELECT 0, NOW()::TEXT, 'initial'
WHERE NOT EXISTS (SELECT 1 FROM meta_schema_version);
"""


# =============================================================================
# MIGRATOR
# =============================================================================


class MetaStoreMigrator:
    """Applies schema migrations for the MetaStore.

    Discovers migration modules, computes pending migrations,
    and applies them in order.

    Args:
        driver: A database driver implementing ``MigrationDriver``.
        dialect: ``"sqlite"`` or ``"postgres"``.

    Example:
        >>> migrator = MetaStoreMigrator(driver, SqlDialect.SQLITE)
        >>> applied = await migrator.apply_pending()
        >>> print(f"Applied migrations: {applied}")
    """

    def __init__(self, driver: Any, dialect: SqlDialect) -> None:
        self._driver = driver
        self._dialect = dialect

    async def ensure_version_table(self) -> None:
        """Create the schema version table if it doesn't exist."""
        await self._driver.execute_script(_SCHEMA_VERSION_DDL)
        seed = (
            _SCHEMA_VERSION_SEED if self._dialect == SqlDialect.SQLITE else _SCHEMA_VERSION_SEED_PG
        )
        await self._driver.execute_script(seed)

    async def get_current_version(self) -> int:
        """Read the current schema version.

        Returns:
            Current version integer (0 if no migrations applied).
        """
        await self.ensure_version_table()
        row = await self._driver.fetchone(
            "SELECT version FROM meta_schema_version ORDER BY version DESC LIMIT 1"
        )
        return row["version"] if row else 0

    def discover_migrations(self) -> list[MigrationModule]:
        """Scan the migrations package for migration modules.

        Returns:
            List of ``MigrationModule`` sorted by VERSION ascending.
        """
        from . import migrations as migrations_pkg

        modules: list[MigrationModule] = []
        for importer, modname, _ispkg in pkgutil.iter_modules(
            migrations_pkg.__path__, prefix=migrations_pkg.__name__ + "."
        ):
            if modname.endswith("__init__"):
                continue
            try:
                mod = importlib.import_module(modname)
                version = getattr(mod, "VERSION", None)
                if version is None:
                    logger.warning("Migration %s has no VERSION, skipping", modname)
                    continue
                modules.append(
                    MigrationModule(
                        version=version,
                        description=getattr(mod, "DESCRIPTION", ""),
                        sqlite_up=getattr(mod, "SQLITE_UP", ""),
                        postgres_up=getattr(mod, "POSTGRES_UP", ""),
                        sqlite_down=getattr(mod, "SQLITE_DOWN", ""),
                        postgres_down=getattr(mod, "POSTGRES_DOWN", ""),
                        module_name=modname,
                    )
                )
            except Exception:
                logger.exception("Failed to load migration module %s", modname)

        modules.sort(key=lambda m: m.version)
        return modules

    async def get_pending(self) -> list[MigrationModule]:
        """Return migrations that have not yet been applied.

        Returns:
            List of pending ``MigrationModule`` in apply order.
        """
        current = await self.get_current_version()
        all_migrations = self.discover_migrations()
        return [m for m in all_migrations if m.version > current]

    async def apply_pending(self) -> list[int]:
        """Apply all pending migrations.

        Each migration runs as a unit.  If a migration fails, the
        exception is propagated and subsequent migrations are not applied.

        Returns:
            List of applied migration version numbers.
        """
        pending = await self.get_pending()
        if not pending:
            logger.debug("No pending migrations")
            return []

        applied: list[int] = []
        for migration in pending:
            ddl = (
                migration.sqlite_up if self._dialect == SqlDialect.SQLITE else migration.postgres_up
            )
            if not ddl.strip():
                logger.warning(
                    "Migration %04d has empty DDL for %s, skipping",
                    migration.version,
                    self._dialect.value,
                )
                continue

            logger.info(
                "Applying migration %04d: %s",
                migration.version,
                migration.description,
            )
            try:
                await self._driver.execute_script(ddl)
                # Record the applied version
                if self._dialect == SqlDialect.SQLITE:
                    await self._driver.execute(
                        "INSERT INTO meta_schema_version (version, applied_at, description) "
                        "VALUES (?, datetime('now'), ?)",
                        (migration.version, migration.description),
                    )
                else:
                    await self._driver.execute(
                        "INSERT INTO meta_schema_version (version, applied_at, description) "
                        "VALUES ($1, NOW()::TEXT, $2)",
                        (migration.version, migration.description),
                    )
                applied.append(migration.version)
                logger.info("Migration %04d applied successfully", migration.version)
            except Exception:
                logger.exception(
                    "Migration %04d FAILED — subsequent migrations skipped",
                    migration.version,
                )
                raise

        return applied

    async def rollback_to(self, target_version: int) -> list[int]:
        """Roll back migrations down to (but not including) target_version.

        Applies DOWN scripts in reverse order.

        Args:
            target_version: Version to roll back to.

        Returns:
            List of rolled-back version numbers.
        """
        current = await self.get_current_version()
        if current <= target_version:
            return []

        all_migrations = self.discover_migrations()
        to_rollback = sorted(
            [m for m in all_migrations if target_version < m.version <= current],
            key=lambda m: m.version,
            reverse=True,
        )

        rolled_back: list[int] = []
        for migration in to_rollback:
            ddl = (
                migration.sqlite_down
                if self._dialect == SqlDialect.SQLITE
                else migration.postgres_down
            )
            logger.info("Rolling back migration %04d", migration.version)
            await self._driver.execute_script(ddl)
            await self._driver.execute(
                "DELETE FROM meta_schema_version WHERE version = "
                + ("?" if self._dialect == SqlDialect.SQLITE else "$1"),
                (migration.version,),
            )
            rolled_back.append(migration.version)
            logger.info("Migration %04d rolled back", migration.version)

        return rolled_back
