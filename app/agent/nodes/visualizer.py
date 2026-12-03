"""Parallel Dynamic Visualizer node: profiles DataFrames, pivots comparisons, formats dates."""

import json
import re
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import VISUALIZER_SYSTEM_PROMPT
from app.agent.state import AgentState
from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings
from app.core.llm_factory import get_llm
from app.core.logging import get_logger
from app.tools.schemas import ChartSpec

logger = get_logger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_MAX_VISUAL_ROWS = 500
_DEFAULT_COLORS = [
    "#2563eb",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
]
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([T ]\d{2}:\d{2}:\d{2}(\.\d+)?Z?)?$")


def _format_date_labels(series: pd.Series) -> pd.Series:
    """Format datetime or ISO date strings into clean human labels like 'July 2026' or '15 Jul 2026'."""
    if series.empty:
        return series

    is_dt = pd.api.types.is_datetime64_any_dtype(series)
    if not is_dt:
        sample = series.dropna().astype(str).head(10).tolist()
        if not sample or not all(_ISO_DATE_RE.match(s.strip()) for s in sample):
            return series
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        parsed = series

    valid = parsed.dropna()
    if valid.empty:
        return series

    # If all dates are the 1st of the month (monthly aggregation), show "July 2026" / "Jul 2026"
    if (valid.dt.day == 1).all():
        fmt = "%B %Y" if len(series) <= 12 else "%b %Y"
    else:
        fmt = "%d %b %Y"

    return parsed.apply(lambda dt: dt.strftime(fmt) if pd.notna(dt) else "")


def _safe_nunique(series: pd.Series) -> int:
    """Compute unique count safely even if cells contain unhashable list/dict objects."""
    try:
        return int(series.nunique())
    except TypeError:
        return int(series.dropna().astype(str).nunique())


def _safe_has_duplicates(series: pd.Series) -> bool:
    """Check for duplicate values safely even if cells contain unhashable objects."""
    try:
        return bool(series.duplicated().any())
    except TypeError:
        return bool(series.dropna().astype(str).duplicated().any())


def _is_hashable_series(series: pd.Series) -> bool:
    """Return True if series values are hashable (safe for grouping/pivoting)."""
    try:
        series.nunique()
        return True
    except TypeError:
        return False


def _heuristic_chart_decision(
    df: pd.DataFrame,
    query: str = "",
) -> tuple[str, str | None, list[str], str | None, str]:
    """Deterministic fallback chart selection based on query intent + DataFrame shape."""
    if df.empty:
        return "none", None, [], None, ""

    q_lower = query.lower()
    num_cols = [str(c) for c in df.select_dtypes(include=["number"]).columns]
    non_num_cols = [
        str(c)
        for c in df.columns
        if str(c) not in num_cols and _is_hashable_series(df[c])
    ]

    if len(df) == 1 and len(num_cols) >= 1:
        return "kpi_card", None, [num_cols[0]], None, f"{num_cols[0]}"

    # Detect long-format comparison: x_col + series_col + numeric metric
    series_col: str | None = None
    if len(non_num_cols) >= 2 and len(num_cols) >= 1:
        x_cand, s_cand = non_num_cols[0], non_num_cols[1]
        if _safe_has_duplicates(df[x_cand]) and 2 <= _safe_nunique(df[s_cand]) <= 8:
            series_col = s_cand

    if non_num_cols and num_cols and len(df) <= 60:
        x_col = non_num_cols[0]
        if any(w in q_lower for w in ("share", "percentage", "proportion", "pie", "donut")) and (
            _safe_nunique(df[x_col]) <= 8 and not series_col
        ):
            return "donut_chart", x_col, [num_cols[0]], None, f"{num_cols[0]} by {x_col}"

        if any(w in q_lower for w in ("trend", "over time", "history", "daily", "monthly")) and (
            _safe_nunique(df[x_col]) > 4
        ):
            return "line_chart", x_col, [num_cols[0]], series_col, f"{num_cols[0]} over {x_col}"

        return "bar_chart", x_col, [num_cols[0]], series_col, f"{num_cols[0]} by {x_col}"

    if len(num_cols) >= 2 and not non_num_cols:
        return "scatter_plot", num_cols[0], [num_cols[1]], None, f"{num_cols[1]} vs {num_cols[0]}"

    return "table", None, [str(c) for c in df.columns], None, "Query Results"


def make_visualizer_node(settings: Settings, registry: ConnectorRegistry):
    """Build the parallel visualizer node."""
    fast_llm = get_llm(tier="fast", streaming=False, settings=settings)

    async def visualizer_node(state: AgentState) -> dict[str, Any]:
        if state.get("visual_spec"):
            return {}

        df_ids = state.get("active_dataframe_ids") or []
        if not df_ids:
            return {"visual_spec": ChartSpec(type="none").model_dump()}

        latest_id = df_ids[-1]
        df = registry.df_cache.get(latest_id)
        if df is None or df.empty:
            return {"visual_spec": ChartSpec(type="none").model_dump()}

        query = state.get("rewritten_query") or state.get("user_query") or ""
        scratchpad = state.get("scratchpad") or []

        profile = {
            "row_count": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
            "unique_counts": {str(c): _safe_nunique(df[c]) for c in df.columns},
            "sample_rows": json.loads(df.head(5).to_json(orient="records", date_format="iso")),
        }

        chart_type, x_col, y_cols, series_col, title = _heuristic_chart_decision(df, query)
        try:
            resp = await fast_llm.ainvoke(
                [
                    SystemMessage(content=VISUALIZER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"User Query: {query}\n"
                            f"Analysis Notes: {'; '.join(scratchpad[-3:]) or 'none'}\n"
                            f"DataFrame Profile:\n{json.dumps(profile, default=str)}"
                        )
                    ),
                ]
            )
            match = _JSON_BLOCK_RE.search(str(resp.content).strip())
            if match:
                parsed = json.loads(match.group(0))
                valid_cols = set(profile["columns"])
                cand_type = parsed.get("chart_type", chart_type)
                cand_x = parsed.get("x_col")
                cand_y = [c for c in (parsed.get("y_cols") or []) if c in valid_cols]
                cand_series = parsed.get("series_col")
                if cand_x and cand_x not in valid_cols:
                    cand_x = None
                if cand_series and cand_series not in valid_cols:
                    cand_series = None
                if cand_type in (
                    "line_chart",
                    "bar_chart",
                    "donut_chart",
                    "scatter_plot",
                    "kpi_card",
                    "table",
                    "none",
                ):
                    chart_type = cand_type
                    x_col = cand_x
                    series_col = cand_series
                    if cand_y:
                        y_cols = cand_y
                    if parsed.get("title"):
                        title = str(parsed["title"])[:200]
        except Exception as exc:
            logger.warning("visualizer_llm_fallback", error=str(exc))

        if chart_type == "none":
            return {"visual_spec": ChartSpec(type="none").model_dump()}

        work_df = df.copy()

        # Pivot long-format comparison data into wide multi-series columns
        if (
            series_col
            and x_col
            and len(y_cols) == 1
            and series_col != x_col
            and chart_type in ("bar_chart", "line_chart")
            and _is_hashable_series(work_df[x_col])
            and _is_hashable_series(work_df[series_col])
            and 2 <= _safe_nunique(work_df[series_col]) <= 10
        ):
            metric_col = y_cols[0]
            pivoted = (
                work_df.pivot_table(
                    index=x_col,
                    columns=series_col,
                    values=metric_col,
                    aggfunc="sum",
                    fill_value=0,
                )
                .reset_index()
            )
            pivoted.columns = [str(c) for c in pivoted.columns]
            work_df = pivoted
            y_cols = [c for c in pivoted.columns if c != x_col]

        # Format date/timestamp X-axis cleanly (e.g. "July 2026" or "15 Jul 2026")
        if x_col and x_col in work_df.columns and chart_type != "scatter_plot":
            work_df[x_col] = _format_date_labels(work_df[x_col])

        selected = []
        if x_col and x_col in work_df.columns:
            selected.append(x_col)
        for yc in y_cols:
            if yc in work_df.columns and yc not in selected:
                selected.append(yc)

        sliced = (work_df[selected] if selected else work_df).head(_MAX_VISUAL_ROWS)
        raw_data = json.loads(sliced.to_json(orient="records", date_format="iso"))

        colors = _DEFAULT_COLORS[: max(len(y_cols), len(raw_data) if chart_type == "donut_chart" else 1)]
        spec = ChartSpec(
            type=chart_type,
            title=title,
            config={
                "dataframe_id": latest_id,
                "x_col": x_col,
                "y_cols": y_cols,
                "colors": colors,
                "is_comparison": len(y_cols) > 1,
                "row_count": len(raw_data),
            },
            data=raw_data,
        )
        return {"visual_spec": spec.model_dump()}

    return visualizer_node
