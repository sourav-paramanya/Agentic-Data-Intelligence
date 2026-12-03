"""Contextualizer node: rewrites follow-ups and routes between fast, standard, and deep."""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import CONTEXTUALIZER_SYSTEM_PROMPT
from app.agent.state import AgentState
from app.core.config import Settings
from app.core.llm_factory import get_llm
from app.core.logging import get_logger

logger = get_logger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    match = _JSON_BLOCK_RE.search(text.strip())
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def make_contextualizer_node(settings: Settings):
    """Build the query contextualizer & 3-tier router node."""
    fast_llm = get_llm(tier="fast", streaming=False, settings=settings)

    async def contextualizer_node(state: AgentState) -> dict[str, Any]:
        user_query = state.get("user_query", "").strip()
        summary = state.get("running_summary", "").strip()

        window_size = settings.MEMORY_WINDOW_TURNS * 2
        recent_msgs = [
            m
            for m in state.get("messages", [])[-window_size:]
            if getattr(m, "type", "") in ("human", "ai")
        ]
        history_lines = []
        for m in recent_msgs[:-1]:
            role = "User" if m.type == "human" else "Assistant"
            history_lines.append(f"{role}: {str(m.content)[:400]}")

        context_prompt = (
            f"Conversation Summary:\n{summary or '(none)'}\n\n"
            f"Recent Turns:\n{chr(10).join(history_lines) or '(none)'}\n\n"
            f"Latest User Message:\n{user_query}"
        )

        rewritten = user_query
        route_tier = "standard"

        try:
            resp = await fast_llm.ainvoke(
                [
                    SystemMessage(content=CONTEXTUALIZER_SYSTEM_PROMPT),
                    HumanMessage(content=context_prompt),
                ]
            )
            parsed = _extract_json(str(resp.content))
            if parsed.get("rewritten_query"):
                rewritten = str(parsed["rewritten_query"]).strip()
            if parsed.get("route_tier") in ("fast", "standard", "deep"):
                route_tier = parsed["route_tier"]
        except Exception as exc:
            logger.warning("contextualizer_fallback", error=str(exc))

        return {
            "rewritten_query": rewritten,
            "route_tier": route_tier,
            "scratchpad": [],
            "active_dataframe_ids": [],
            "citations": [],
            "visual_spec": None,
            "tool_iterations": 0,
            "last_tool_had_error": False,
            "last_tool_names": [],
        }

    return contextualizer_node
