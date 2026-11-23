"""Read current memory text within a scope without building a second index."""

from __future__ import annotations

from typing import Any

from .dialect import SqlDialect, decode_json, placeholder


def memory_text_query(dialect: SqlDialect) -> str:
    """Project one row per memory, including rows written before scope facts."""
    postgres = dialect == SqlDialect.POSTGRES
    true_value = "'true'::jsonb" if postgres else "'true'"

    def fact(key: str) -> str:
        return f"""(SELECT f.value_json FROM meta_facts f
                    WHERE f.entity_id = e.entity_id AND f.key = '{key}' AND f.is_current = TRUE
                    ORDER BY f.namespace DESC, f.created_at DESC, f.fact_id DESC LIMIT 1)"""

    def string(value: str) -> str:
        return f"({value} #>> '{{}}')" if postgres else f"CAST(json_extract({value}, '$') AS TEXT)"

    # The canonical key is memory_item://TENANT/WORKSPACE/ID. Require both
    # separators before extracting legacy values, as the hydrator does.
    if postgres:
        tenant_key = "split_part(key_tail, '/', 1)"
        workspace_key = "split_part(key_tail, '/', 2)"
        valid_key = "length(key_tail) - length(replace(key_tail, '/', '')) >= 2"
    else:
        after_tenant = "substr(key_tail, instr(key_tail, '/') + 1)"
        tenant_key = "substr(key_tail, 1, instr(key_tail, '/') - 1)"
        workspace_key = f"substr({after_tenant}, 1, instr({after_tenant}, '/') - 1)"
        valid_key = f"instr(key_tail, '/') > 0 AND instr({after_tenant}, '/') > 0"

    return f"""
        WITH scoped AS (
            SELECT e.entity_id, e.created_at,
                   CASE WHEN substr(e.natural_key, 1, 14) = 'memory_item://'
                        THEN substr(e.natural_key, 15) END AS key_tail,
                   {string(fact('memory.tenant_id'))} AS tenant,
                   {string(fact('memory.workspace_id'))} AS workspace
            FROM meta_entities e WHERE e.entity_type = 'memory_item'
        )
        SELECT e.entity_id, {fact('memory.text')} AS text, {fact('memory.summary')} AS summary
        FROM scoped e
        WHERE coalesce(tenant, CASE WHEN {valid_key} THEN {tenant_key} ELSE 'default' END)
                  = {placeholder(dialect, 1)}
          AND coalesce(workspace, CASE WHEN {valid_key} THEN {workspace_key} ELSE 'default' END)
                  = {placeholder(dialect, 2)}
          AND NOT EXISTS (
            SELECT 1 FROM meta_facts f
            WHERE f.entity_id = e.entity_id AND f.is_current = TRUE AND f.value_json = {true_value}
              AND (f.key = 'memory.tombstone' OR (f.key = 'memory.recall_revoked' AND f.namespace = 'system'))
          )
        ORDER BY e.created_at DESC NULLS LAST, e.entity_id
    """


def memory_text_row(row: Any) -> tuple[str, str, str]:
    text = decode_json(row["text"])
    summary = decode_json(row["summary"])
    return row["entity_id"], str(text) if text is not None else "", summary if isinstance(summary, str) else ""
