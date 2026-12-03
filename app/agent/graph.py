"""Compiles the 3-tier cyclical LangGraph StateGraph with parallel Visualizer + Synthesizer."""

from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes.contextualizer import make_contextualizer_node
from app.agent.nodes.supervisor import make_supervisor_nodes
from app.agent.nodes.synthesizer import make_synthesizer_node
from app.agent.nodes.visualizer import make_visualizer_node
from app.agent.state import AgentState
from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings


def build_agent_graph(
    settings: Settings,
    registry: ConnectorRegistry,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver,
):
    """Construct and compile the 3-tier Agentic Data Intelligence StateGraph."""
    contextualizer = make_contextualizer_node(settings)
    supervisor, tool_executor = make_supervisor_nodes(
        settings=settings,
        tools=tools,
        sql_dialect=registry.sql.dialect,
    )
    visualizer = make_visualizer_node(settings=settings, registry=registry)
    synthesizer = make_synthesizer_node(settings=settings)

    def route_after_contextualizer(state: AgentState) -> str:
        if state.get("route_tier") == "fast":
            return "synthesizer"
        return "supervisor"

    def route_after_supervisor(state: AgentState):
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tool_executor"
        return ["visualizer", "synthesizer"]

    def route_after_tools(state: AgentState):
        # Standard Path fast-track bypass: only skip reflection after a data-returning tool
        # (execute_sql_query or search_documents), never after discovery tools (list_tables/get_table_schema).
        terminal_tools = {"execute_sql_query", "search_documents"}
        last_tools = state.get("last_tool_names") or []
        if (
            state.get("route_tier") == "standard"
            and not state.get("last_tool_had_error")
            and any(t in terminal_tools for t in last_tools)
        ):
            return ["visualizer", "synthesizer"]
        # Guard against exceeding iteration budget
        if state.get("tool_iterations", 0) >= settings.MAX_TOOL_ITERATIONS:
            return ["visualizer", "synthesizer"]
        return "supervisor"

    graph = StateGraph(AgentState)
    graph.add_node("contextualizer", contextualizer)
    graph.add_node("supervisor", supervisor)
    graph.add_node("tool_executor", tool_executor)
    graph.add_node("visualizer", visualizer)
    graph.add_node("synthesizer", synthesizer)

    graph.add_edge(START, "contextualizer")
    graph.add_conditional_edges(
        "contextualizer",
        route_after_contextualizer,
        {"synthesizer": "synthesizer", "supervisor": "supervisor"},
    )
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "tool_executor": "tool_executor",
            "visualizer": "visualizer",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_conditional_edges(
        "tool_executor",
        route_after_tools,
        {
            "supervisor": "supervisor",
            "visualizer": "visualizer",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_edge("visualizer", END)
    graph.add_edge("synthesizer", END)

    return graph.compile(checkpointer=checkpointer)
