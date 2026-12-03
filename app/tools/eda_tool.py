"""Sandboxed subprocess Python EDA tool for Pandas/NumPy analysis."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from langchain_core.tools import BaseTool, tool

from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings
from app.core.security import PythonSandboxSecurityError, validate_python_sandbox_code
from app.tools.schemas import RunPythonAnalysisInput

_SANDBOX_RUNNER = """
import io
import json
import sys
import contextlib
import pandas as pd
import numpy as np

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    in_parquet = payload.get("in_parquet")
    out_parquet = payload.get("out_parquet")

    df = pd.read_parquet(in_parquet) if in_parquet else None
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "len": len,
        "list": list, "max": max, "min": min, "pow": pow, "print": print,
        "range": range, "round": round, "set": set, "sorted": sorted,
        "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        "__import__": __import__,
    }
    env = {"__builtins__": safe_builtins, "pd": pd, "np": np, "df": df}

    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        exec(compile(code, "<eda_sandbox>", "exec"), env, env)

    result_df = env.get("result_df")
    has_new_df = isinstance(result_df, pd.DataFrame)
    if has_new_df and out_parquet:
        result_df.to_parquet(out_parquet, engine="pyarrow", index=False)

    result_val = env.get("result")
    summary = ""
    if result_val is not None:
        summary = str(result_val)[:4000]

    print(
        json.dumps(
            {
                "stdout": stdout_buf.getvalue()[:4000],
                "result_summary": summary,
                "has_new_df": has_new_df,
                "new_df_rows": int(len(result_df)) if has_new_df else 0,
                "new_df_cols": [str(c) for c in result_df.columns] if has_new_df else [],
            }
        )
    )

if __name__ == "__main__":
    main()
"""


def make_eda_tool(settings: Settings, registry: ConnectorRegistry) -> BaseTool:
    """Create the sandboxed run_python_analysis tool."""

    @tool("run_python_analysis", args_schema=RunPythonAnalysisInput)
    def run_python_analysis(code: str, dataframe_id: str | None = None) -> str:
        """Run sandboxed Pandas/NumPy Python analysis on a cached DataFrame (`df`)."""
        try:
            validate_python_sandbox_code(code)
        except PythonSandboxSecurityError as exc:
            return f"Python sandbox security rejection: {exc}"

        try:
            with tempfile.TemporaryDirectory(prefix="adi_eda_") as tmp_dir:
                tmp = Path(tmp_dir)
                in_parquet: str | None = None
                if dataframe_id:
                    df = registry.df_cache.get(dataframe_id)
                    if df is None:
                        return (
                            f"Error: dataframe_id '{dataframe_id}' not found or expired. "
                            "Re-run execute_sql_query first."
                        )
                    in_path = tmp / "input.parquet"
                    df.to_parquet(in_path, engine="pyarrow", index=False)
                    in_parquet = str(in_path)

                out_path = tmp / "output.parquet"
                runner_path = tmp / "runner.py"
                runner_path.write_text(_SANDBOX_RUNNER, encoding="utf-8")

                proc = subprocess.run(
                    [sys.executable, str(runner_path)],
                    input=json.dumps(
                        {
                            "code": code,
                            "in_parquet": in_parquet,
                            "out_parquet": str(out_path),
                        }
                    ),
                    capture_output=True,
                    text=True,
                    timeout=settings.PYTHON_SANDBOX_TIMEOUT_SEC,
                    check=False,
                )

                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or "Unknown error").strip()
                    return f"Python execution error: {err_msg[-1500:]}"

                lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                if not lines:
                    return "Python execution finished with no output."
                meta = json.loads(lines[-1])

                new_df_id: str | None = None
                preview_rows = []
                if meta.get("has_new_df") and out_path.exists():
                    new_df = pd.read_parquet(out_path, engine="pyarrow")
                    new_df_id = registry.df_cache.put(
                        new_df, ttl_sec=settings.DATAFRAME_CACHE_TTL_SEC
                    )
                    preview_rows = json.loads(
                        new_df.head(10).to_json(orient="records", date_format="iso")
                    )

                return json.dumps(
                    {
                        "stdout": meta.get("stdout", ""),
                        "result_summary": meta.get("result_summary", ""),
                        "new_dataframe_id": new_df_id,
                        "new_df_rows": meta.get("new_df_rows", 0),
                        "new_df_cols": meta.get("new_df_cols", []),
                        "preview_rows": preview_rows,
                    },
                    indent=2,
                    default=str,
                )
        except subprocess.TimeoutExpired:
            return (
                f"Python execution timed out after {settings.PYTHON_SANDBOX_TIMEOUT_SEC}s. "
                "Simplify the computation or pre-aggregate in SQL."
            )
        except Exception as exc:
            return f"Tool error in run_python_analysis: {exc}"

    return run_python_analysis
