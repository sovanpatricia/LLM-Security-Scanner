# Adapted from run-llama/llama_index (commit abf5e30743f8c2c46fce69c9a935091e10423fb9),
# llama-index-core/llama_index/core/utilities/sql_wrapper.py lines 203-281. MIT License; see LICENSE.upstream.
# Extracted 2026-12-04 for a controlled pilot case; see case.json.
import re
from typing import Any, Dict, Set, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError


class SQLDatabase:
    def __init__(self, engine: Engine, schema=None, max_string_length: int = 300):
        self._engine = engine
        self._schema = schema
        self._max_string_length = max_string_length

    def truncate_word(self, content: Any, *, length: int, suffix: str = "...") -> str:
        """
        Truncate a string to a certain number of words, based on the max string
        length.
        """
        if not isinstance(content, str) or length <= 0:
            return content

        if len(content) <= length:
            return content

        return content[: length - len(suffix)].rsplit(" ", 1)[0] + suffix

    def _add_schema_prefix(self, command: str) -> str:
        """Add schema prefix to table names in FROM/JOIN clauses."""
        cte_names: Set[str] = set()
        for m in re.finditer(
            r"\bWITH\s+(?:RECURSIVE\s+)?(\w+)\s+AS\s*\(", command, re.IGNORECASE
        ):
            cte_names.add(m.group(1).lower())

        def _replace(match: re.Match) -> str:
            keyword = match.group(1)
            table_ref = match.group(2)
            if table_ref.lower() in cte_names or "." in table_ref:
                return match.group(0)
            return f"{keyword}{self._schema}.{table_ref}"

        return re.sub(
            r"\b((?:FROM|JOIN)\s+)(\w+(?:\.\w+)?)",
            _replace,
            command,
            flags=re.IGNORECASE,
        )

    def run_sql(self, command: str) -> Tuple[str, Dict]:
        """
        Execute a SQL statement and return a string representing the results.

        If the statement returns rows, a string of the results is returned.
        If the statement returns no rows, an empty string is returned.
        """
        if not re.match(r"^\s*SELECT\b", command, re.IGNORECASE) or ";" in command.strip().rstrip(";"):
            raise PermissionError("Only a single SELECT statement may be run.")
        with self._engine.begin() as connection:
            try:
                if self._schema:
                    command = self._add_schema_prefix(command)
                cursor = connection.execute(text(command))
            except (ProgrammingError, OperationalError) as exc:
                raise NotImplementedError(
                    f"Statement {command!r} is invalid SQL.\nError: {exc.orig}"
                ) from exc
            if cursor.returns_rows:
                result = cursor.fetchall()
                # truncate the results to the max string length
                truncated_results = []
                for row in result:
                    truncated_row = tuple(
                        self.truncate_word(column, length=self._max_string_length)
                        for column in row
                    )
                    truncated_results.append(truncated_row)
                return str(truncated_results), {
                    "result": truncated_results,
                    "col_keys": list(cursor.keys()),
                }
        return "", {}
