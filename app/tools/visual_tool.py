"""Pure-Python chart specification tool that attaches raw cached DataFrame rows."""

import json

from langchain_core.tools import BaseTool, tool

from app.connectors.registry import ConnectorRegistry
from app.tools.schemas import ChartSpec, ChartType, GenerateChartSpecInput

_MAX_CHART_ROWS = 500


def make_visual_tool(registry: ConnectorRegistry) -> BaseTool:
    """Create the generate_chart_spec tool bound to the DataFrame cache."""

    @tool("generate_chart_spec", args_schema=GenerateChartSpecInput)
    def generate_chart_spec(
        dataframe_id: str,
        chart_type: ChartType,
        title: str,
        x_col: str | None = None,
        y_cols: list[str] | None = None,
    ) -> str:
        """Validate chart config against cached DataFrame and attach raw rows programmatically."""
        try:
            if chart_type == "none":
                return ChartSpec(type="none", title=title).model_dump_json()

            df = registry.df_cache.get(dataframe_id)
            if df is None:
                return (
                    f"Error: dataframe_id '{dataframe_id}' not found or expired. "
                    "Execute SQL or Python analysis first."
                )

            cols = {str(c) for c in df.columns}
            if x_col and x_col not in cols:
                return f"Error: x_col '{x_col}' not in DataFrame columns {sorted(cols)}."

            y_list = y_cols or []
            missing_y = [c for c in y_list if c not in cols]
            if missing_y:
                return f"Error: y_cols {missing_y} not in DataFrame columns {sorted(cols)}."

            selected_cols = []
            if x_col:
                selected_cols.append(x_col)
            for yc in y_list:
                if yc not in selected_cols:
                    selected_cols.append(yc)

            sliced = df[selected_cols] if selected_cols else df
            sliced = sliced.head(_MAX_CHART_ROWS)
            data = json.loads(sliced.to_json(orient="records", date_format="iso"))

            spec = ChartSpec(
                type=chart_type,
                title=title,
                config={
                    "dataframe_id": dataframe_id,
                    "x_col": x_col,
                    "y_cols": y_list,
                    "row_count": len(data),
                },
                data=data,
            )
            return spec.model_dump_json()
        except Exception as exc:
            return f"Tool error in generate_chart_spec: {exc}"

    return generate_chart_spec
