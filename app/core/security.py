"""Security validators for read-only SQL enforcement and Python sandbox AST checks."""

import ast

import sqlglot
from sqlglot import exp


class SQLSecurityError(ValueError):
    """Raised when a SQL query violates read-only or single-statement policy."""


class PythonSandboxSecurityError(ValueError):
    """Raised when Python EDA code violates sandbox AST restrictions."""


# SQLGlot AST node types that mutate state or execute privileged commands
_FORBIDDEN_SQL_NODES: tuple[type[exp.Expression], ...] = tuple(
    node
    for node in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "Merge", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Use", None),
        getattr(exp, "Set", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Execute", None),
        getattr(exp, "Call", None),
    )
    if node is not None
)

_ALLOWED_SQL_ROOTS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Subquery,
)

_SQLGLOT_DIALECT_MAP = {
    "postgresql": "postgres",
    "postgres": "postgres",
    "mysql": "mysql",
    "duckdb": "duckdb",
    "sqlite": "sqlite",
}


def validate_read_only_sql(sql: str, dialect: str | None = None) -> str:
    """Validate that `sql` is a single, strictly read-only SELECT/CTE/UNION query.

    Returns the normalized SQL string if valid, or raises SQLSecurityError.
    """
    cleaned = (sql or "").strip()
    if not cleaned:
        raise SQLSecurityError("SQL query is empty.")

    target_dialect = _SQLGLOT_DIALECT_MAP.get((dialect or "").lower())

    try:
        expressions = sqlglot.parse(cleaned, read=target_dialect)
    except sqlglot.errors.ParseError as exc:
        raise SQLSecurityError(f"SQL syntax error: {exc}") from exc

    non_empty = [e for e in expressions if e is not None]
    if len(non_empty) == 0:
        raise SQLSecurityError("SQL query is empty.")
    if len(non_empty) > 1:
        raise SQLSecurityError(
            "Multiple SQL statements are not allowed. Submit a single SELECT query."
        )

    root = non_empty[0]
    if not isinstance(root, _ALLOWED_SQL_ROOTS):
        raise SQLSecurityError(
            f"Only read-only SELECT queries are allowed; got '{type(root).__name__}'."
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_SQL_NODES):
            raise SQLSecurityError(
                f"Forbidden SQL operation detected in query: '{type(node).__name__}'."
            )

    return cleaned


_ALLOWED_PYTHON_IMPORTS = frozenset(
    {
        "pandas",
        "numpy",
        "math",
        "statistics",
        "datetime",
        "collections",
        "itertools",
        "json",
        "re",
        "scipy",
    }
)

_FORBIDDEN_PYTHON_CALLS = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "exit",
        "quit",
    }
)

_FORBIDDEN_DUNDER_ATTRS = frozenset(
    {
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__code__",
        "__closure__",
        "__dict__",
    }
)


def validate_python_sandbox_code(code: str) -> None:
    """Validate Python EDA code via AST inspection before sandboxed execution.

    Raises PythonSandboxSecurityError if any unsafe import, call, or dunder access is found.
    """
    cleaned = (code or "").strip()
    if not cleaned:
        raise PythonSandboxSecurityError("Python code is empty.")

    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as exc:
        raise PythonSandboxSecurityError(f"Python syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in _ALLOWED_PYTHON_IMPORTS:
                    raise PythonSandboxSecurityError(
                        f"Import of '{alias.name}' is not permitted in the EDA sandbox."
                    )
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in _ALLOWED_PYTHON_IMPORTS:
                raise PythonSandboxSecurityError(
                    f"Import from '{node.module}' is not permitted in the EDA sandbox."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_PYTHON_CALLS:
                raise PythonSandboxSecurityError(
                    f"Call to '{node.func.id}()' is not permitted in the EDA sandbox."
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_DUNDER_ATTRS:
                raise PythonSandboxSecurityError(
                    f"Access to '{node.attr}' is not permitted in the EDA sandbox."
                )
