"""Unit tests for SQL read-only AST validation and Python sandbox AST checks."""

import pytest

from app.core.security import (
    PythonSandboxSecurityError,
    SQLSecurityError,
    validate_python_sandbox_code,
    validate_read_only_sql,
)


class TestSQLSecurity:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM orders LIMIT 10",
            "WITH cte AS (SELECT id, total FROM orders WHERE total > 100) SELECT * FROM cte",
            "SELECT region, SUM(amount) FROM sales GROUP BY region "
            "UNION ALL SELECT 'all', SUM(amount) FROM sales",
        ],
    )
    def test_valid_select_queries(self, sql: str) -> None:
        assert validate_read_only_sql(sql, dialect="sqlite") == sql

    @pytest.mark.parametrize(
        "sql",
        [
            "",
            "   ",
            "DELETE FROM orders WHERE id = 1",
            "DROP TABLE orders",
            "UPDATE orders SET total = 0",
            "INSERT INTO orders VALUES (1, 2)",
            "SELECT 1; DROP TABLE orders;",
            "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
            "PRAGMA table_info('orders')",
            "COPY orders TO '/tmp/out.csv'",
        ],
    )
    def test_forbidden_sql_queries_raise(self, sql: str) -> None:
        with pytest.raises(SQLSecurityError):
            validate_read_only_sql(sql, dialect="postgresql")


class TestPythonSandboxSecurity:
    def test_valid_pandas_analysis(self) -> None:
        code = (
            "import pandas as pd\n"
            "import numpy as np\n"
            "summary = df.groupby('region')['revenue'].agg(['mean', 'sum'])\n"
            "result = summary.reset_index()\n"
        )
        validate_python_sandbox_code(code)

    @pytest.mark.parametrize(
        "code",
        [
            "import os\nos.system('ls')",
            "from subprocess import Popen\nPopen(['id'])",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "__import__('os').listdir('.')",
            "x = ().__class__.__bases__[0].__subclasses__()",
        ],
    )
    def test_forbidden_python_code_raises(self, code: str) -> None:
        with pytest.raises(PythonSandboxSecurityError):
            validate_python_sandbox_code(code)
