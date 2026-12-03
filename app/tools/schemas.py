"""Pydantic input/output schemas for all 8 pure-Python tools and ChartSpec."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class GetTableSchemaInput(BaseModel):
    table_names: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="List of table names to inspect (max 10).",
    )


class ExecuteSQLInput(BaseModel):
    sql: str = Field(
        ...,
        min_length=1,
        description="Strictly read-only SELECT/CTE/UNION SQL query.",
    )


class SearchDocumentsInput(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language search query.")
    doc_names: list[str] | None = Field(
        default=None,
        description="Optional list of document filenames to filter results.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to return.")


class FetchDocumentSectionInput(BaseModel):
    doc_id: str = Field(..., min_length=1, description="Document ID returned by search_documents.")
    start_page: int = Field(default=1, ge=1, description="1-based start page number.")
    end_page: int = Field(default=3, ge=1, description="1-based end page number (inclusive).")


class RunPythonAnalysisInput(BaseModel):
    code: str = Field(
        ...,
        min_length=1,
        description=(
            "Python code using pandas/numpy/scipy. If dataframe_id is provided, "
            "it is preloaded as `df`. Assign any transformed DataFrame to `result_df` "
            "and print key findings to stdout."
        ),
    )
    dataframe_id: str | None = Field(
        default=None,
        description="Optional cached dataframe_id from execute_sql_query or prior analysis.",
    )


ChartType = Literal[
    "line_chart",
    "bar_chart",
    "donut_chart",
    "scatter_plot",
    "kpi_card",
    "table",
    "none",
]


class GenerateChartSpecInput(BaseModel):
    dataframe_id: str = Field(..., min_length=1, description="Cached dataframe_id to visualize.")
    chart_type: ChartType = Field(..., description="Declarative chart type.")
    x_col: str | None = Field(default=None, description="Column name for X-axis or category.")
    y_cols: list[str] = Field(
        default_factory=list,
        description="Numeric column name(s) for Y-axis or KPI value.",
    )
    title: str = Field(..., min_length=1, max_length=200, description="Chart title.")


class ChartSpec(BaseModel):
    type: ChartType
    title: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    data: list[dict[str, Any]] = Field(default_factory=list)
