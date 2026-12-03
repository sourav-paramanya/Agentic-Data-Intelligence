"""Supervisor & Tool-Executor nodes implementing the 3-tier ReAct + scratchpad loop."""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.agent.prompts import build_supervisor_prompt
from app.agent.state import AgentState
from app.core.config import Settings
from app.core.llm_factory import get_llm
from app.core.logging import get_logger
from app.knowledge_db.loader import get_knowledge_db

logger = get_logger(__name__)


def make_supervisor_nodes(
    settings: Settings,
    tools: list[BaseTool],
    sql_dialect: str,
):
    """Build supervisor_node and tool_executor_node."""
    reasoning_llm = get_llm(tier="reasoning", streaming=False, settings=settings)
    llm_with_tools = reasoning_llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}
    system_prompt = build_supervisor_prompt(sql_dialect)

    async def supervisor_node(state: AgentState) -> dict[str, Any]:
        rewritten = state.get("rewritten_query") or state.get("user_query", "")
        scratchpad = state.get("scratchpad") or []

        # Only include tool calls/results from the CURRENT turn (after the latest HumanMessage)
        all_msgs = state.get("messages", [])
        last_human_idx = -1
        for idx in range(len(all_msgs) - 1, -1, -1):
            if getattr(all_msgs[idx], "type", "") == "human":
                last_human_idx = idx
                break
        current_turn_msgs = all_msgs[last_human_idx + 1 :] if last_human_idx >= 0 else all_msgs
        tool_msgs = [
            m
            for m in current_turn_msgs
            if (getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None))
            or getattr(m, "type", "") == "tool"
        ]

        prompt_msgs = [SystemMessage(content=system_prompt)]
        kb = get_knowledge_db(settings.KNOWLEDGE_DB_DIR)
        kb_context = kb.match_query_context(rewritten)
        if kb_context:
            prompt_msgs.append(
                SystemMessage(
                    content="Domain Knowledge Context (follow DQ rules when calling get_table_schema):\n"
                    + kb_context
                )
            )
        if scratchpad:
            prompt_msgs.append(
                SystemMessage(
                    content="Analysis Scratchpad (verified findings so far):\n- "
                    + "\n- ".join(scratchpad[-8:])
                )
            )
        prompt_msgs.append(HumanMessage(content=rewritten))
        prompt_msgs.extend(tool_msgs[-10:])

        ai_msg = await llm_with_tools.ainvoke(prompt_msgs)
        return {"messages": [ai_msg]}

    async def tool_executor_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []

        new_messages: list[ToolMessage] = []
        df_ids = list(state.get("active_dataframe_ids") or [])
        citations = list(state.get("citations") or [])
        scratchpad = list(state.get("scratchpad") or [])
        visual_spec = state.get("visual_spec")
        had_error = False

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            tc_id = tc["id"]
            tool_obj = tool_map.get(name)

            if tool_obj is None:
                obs = f"Error: unknown tool '{name}'."
                had_error = True
            else:
                try:
                    obs = await tool_obj.ainvoke(args)
                except Exception as exc:
                    obs = f"Tool error in {name}: {exc}"
                    had_error = True

            obs_str = str(obs)
            if obs_str.startswith(("Tool error", "SQL security", "SQL execution error", "Python ", "Error:")):
                had_error = True

            # Extract structured side-effects for downstream nodes
            try:
                parsed = json.loads(obs_str)
                if isinstance(parsed, dict):
                    if parsed.get("dataframe_id"):
                        df_ids.append(parsed["dataframe_id"])
                        scratchpad.append(
                            f"SQL returned {parsed.get('row_count', '?')} rows "
                            f"(df={parsed['dataframe_id']}, cols={parsed.get('columns', [])})."
                        )
                    if parsed.get("new_dataframe_id"):
                        df_ids.append(parsed["new_dataframe_id"])
                        scratchpad.append(
                            f"Python EDA produced df={parsed['new_dataframe_id']} "
                            f"({parsed.get('new_df_rows', '?')} rows)."
                        )
                    elif parsed.get("stdout") and name == "run_python_analysis":
                        scratchpad.append(f"Python EDA output: {parsed['stdout'][:250]}")
                    if parsed.get("type") and "data" in parsed and name == "generate_chart_spec":
                        visual_spec = parsed
                elif isinstance(parsed, list) and name == "search_documents":
                    seen_cites = {
                        (c.get("doc_name"), c.get("page_number")) for c in citations
                    }
                    for hit in parsed:
                        if isinstance(hit, dict) and hit.get("doc_name"):
                            key = (hit.get("doc_name", ""), int(hit.get("page_number", 1)))
                            if key not in seen_cites:
                                seen_cites.add(key)
                                citations.append(
                                    {
                                        "doc_id": hit.get("doc_id", ""),
                                        "doc_name": key[0],
                                        "page_number": key[1],
                                        "snippet": str(hit.get("content", ""))[:200],
                                    }
                                )
                    scratchpad.append(f"Document search returned {len(parsed)} chunks.")
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

            new_messages.append(
                ToolMessage(content=obs_str, tool_call_id=tc_id, name=name)
            )

        return {
            "messages": new_messages,
            "active_dataframe_ids": df_ids,
            "citations": citations,
            "scratchpad": scratchpad,
            "visual_spec": visual_spec,
            "tool_iterations": state.get("tool_iterations", 0) + 1,
            "last_tool_had_error": had_error,
            "last_tool_names": [tc["name"] for tc in tool_calls],
        }

    return supervisor_node, tool_executor_node
