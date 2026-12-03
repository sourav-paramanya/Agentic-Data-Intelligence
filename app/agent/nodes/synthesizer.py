"""Synthesizer node: streams the final grounded response to the user."""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import SYNTHESIZER_SYSTEM_PROMPT
from app.agent.state import AgentState
from app.core.config import Settings
from app.core.llm_factory import get_llm


def make_synthesizer_node(settings: Settings):
    """Build the streaming synthesizer node tagged with `stream_to_user`."""
    fast_llm = get_llm(tier="fast", streaming=True, settings=settings)
    reasoning_llm = get_llm(tier="reasoning", streaming=True, settings=settings)

    async def synthesizer_node(state: AgentState) -> dict[str, Any]:
        route_tier = state.get("route_tier", "standard")
        query = state.get("rewritten_query") or state.get("user_query", "")
        scratchpad = state.get("scratchpad") or []
        citations = state.get("citations") or []

        all_msgs = state.get("messages", [])
        last_human_idx = -1
        for idx in range(len(all_msgs) - 1, -1, -1):
            if getattr(all_msgs[idx], "type", "") == "human":
                last_human_idx = idx
                break
        current_turn_msgs = all_msgs[last_human_idx + 1 :] if last_human_idx >= 0 else all_msgs

        tool_observations = [
            f"[{getattr(m, 'name', 'tool')}] {str(m.content)[:3000]}"
            for m in current_turn_msgs
            if getattr(m, "type", "") == "tool"
        ]

        llm = fast_llm if route_tier == "fast" else reasoning_llm

        if route_tier == "fast" and not tool_observations:
            prompt_msgs = [
                SystemMessage(
                    content=(
                        "You are Agentic Data Intelligence, a helpful analytics & document assistant. "
                        "Reply concisely and naturally."
                    )
                ),
                HumanMessage(content=query),
            ]
        else:
            evidence_block = (
                f"User Question: {query}\n\n"
                f"Analysis Scratchpad:\n{chr(10).join(scratchpad) or '(none)'}\n\n"
                f"Tool Observations:\n{chr(10).join(tool_observations[-6:]) or '(none)'}\n\n"
                f"Citations:\n{json.dumps(citations, indent=2) if citations else '(none)'}"
            )
            prompt_msgs = [
                SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
                HumanMessage(content=evidence_block),
            ]

        response = await llm.ainvoke(
            prompt_msgs,
            config={"tags": ["stream_to_user"]},
        )
        return {"messages": [response]}

    return synthesizer_node
