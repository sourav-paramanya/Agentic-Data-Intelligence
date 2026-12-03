"""LangGraph state definition for the 3-tier Agentic Data Intelligence workflow."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    thread_id: str
    user_query: str
    rewritten_query: str
    route_tier: Literal["fast", "standard", "deep"]
    running_summary: str
    scratchpad: list[str]
    active_dataframe_ids: list[str]
    citations: list[dict[str, Any]]
    visual_spec: dict[str, Any] | None
    tool_iterations: int
    last_tool_had_error: bool
    last_tool_names: list[str]
