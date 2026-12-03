"""SSE streaming chat endpoint (`POST /api/v1/chat/stream`) with thread persistence."""

import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from langchain_core.messages import HumanMessage
from sqlalchemy import insert, select, update
from sse_starlette.sse import EventSourceResponse

from app.api.schemas import ChatStreamRequest
from app.core.logging import get_logger
from app.sync.schema_init import chat_messages_table, conversation_threads_table

logger = get_logger(__name__)
router = APIRouter(tags=["chat"])


def _upsert_thread_and_save_user_msg(
    app_engine: Any,
    thread_id: str,
    user_message: str,
) -> str:
    now = datetime.now(UTC)
    with app_engine.begin() as conn:
        existing = conn.execute(
            select(conversation_threads_table.c.running_summary).where(
                conversation_threads_table.c.thread_id == thread_id
            )
        ).first()
        if existing is None:
            conn.execute(
                insert(conversation_threads_table).values(
                    thread_id=thread_id,
                    title=user_message[:120],
                    running_summary="",
                    turn_count=1,
                    created_at=now,
                    updated_at=now,
                )
            )
            running_summary = ""
        else:
            running_summary = existing[0] or ""
            conn.execute(
                update(conversation_threads_table)
                .where(conversation_threads_table.c.thread_id == thread_id)
                .values(
                    turn_count=conversation_threads_table.c.turn_count + 1,
                    updated_at=now,
                )
            )

        conn.execute(
            insert(chat_messages_table).values(
                id=f"msg_{uuid.uuid4().hex[:12]}",
                thread_id=thread_id,
                role="user",
                content=user_message,
                created_at=now,
            )
        )
    return running_summary


def _save_assistant_msg(
    app_engine: Any,
    thread_id: str,
    content: str,
    execution_path: str | None,
    citations: list[dict[str, Any]],
    visual_spec: dict[str, Any] | None,
    latency_ms: int,
) -> None:
    now = datetime.now(UTC)
    with app_engine.begin() as conn:
        conn.execute(
            insert(chat_messages_table).values(
                id=f"msg_{uuid.uuid4().hex[:12]}",
                thread_id=thread_id,
                role="assistant",
                content=content,
                execution_path=execution_path,
                citations_json=citations,
                visual_spec_json=visual_spec,
                latency_ms=latency_ms,
                created_at=now,
            )
        )


def _sse_event(event: str, payload: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(payload, default=str)}


@router.post("/chat/stream")
async def chat_stream(request: Request, body: ChatStreamRequest) -> EventSourceResponse:
    """Stream typed SSE events (`status`, `token`, `visual`, `citation`, `done`)."""
    settings = request.app.state.settings
    app_engine = request.app.state.app_engine
    graph = request.app.state.agent_graph

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        start_ts = time.perf_counter()
        full_answer_chunks: list[str] = []
        final_visual: dict[str, Any] | None = None
        final_citations: list[dict[str, Any]] = []
        route_tier: str | None = None
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0

        try:
            running_summary = _upsert_thread_and_save_user_msg(
                app_engine, body.thread_id, body.message
            )

            yield _sse_event("status", {"message": "Understanding query and routing..."})

            inputs = {
                "messages": [HumanMessage(content=body.message)],
                "thread_id": body.thread_id,
                "user_query": body.message,
                "running_summary": running_summary,
            }
            config = {
                "configurable": {"thread_id": body.thread_id},
                "recursion_limit": settings.AGENT_RECURSION_LIMIT,
            }

            async for ev in graph.astream_events(inputs, config=config, version="v2"):
                kind = ev.get("event")
                name = ev.get("name", "")
                tags = ev.get("tags") or []

                if kind == "on_chain_start":
                    if name == "supervisor":
                        yield _sse_event("status", {"message": "Planning analytical steps..."})
                    elif name == "tool_executor":
                        yield _sse_event("status", {"message": "Executing tools & fetching data..."})
                    elif name == "visualizer":
                        yield _sse_event("status", {"message": "Preparing visualization..."})
                    elif name == "synthesizer":
                        yield _sse_event("status", {"message": "Synthesizing response..."})

                elif kind == "on_chat_model_stream" and "stream_to_user" in tags:
                    chunk = ev["data"].get("chunk")
                    text_piece = getattr(chunk, "content", "") if chunk else ""
                    if isinstance(text_piece, list):
                        text_piece = "".join(
                            p.get("text", "") for p in text_piece if isinstance(p, dict)
                        )
                    if text_piece:
                        full_answer_chunks.append(text_piece)
                        yield _sse_event("token", {"chunk": text_piece})

                elif kind == "on_chat_model_end":
                    llm_out = ev.get("data", {}).get("output")
                    usage_meta = getattr(llm_out, "usage_metadata", None) if llm_out else None
                    if isinstance(usage_meta, dict):
                        inp = int(usage_meta.get("input_tokens") or 0)
                        out = int(usage_meta.get("output_tokens") or 0)
                        tot = int(usage_meta.get("total_tokens") or (inp + out))
                        total_input_tokens += inp
                        total_output_tokens += out
                        total_tokens += tot
                    elif llm_out:
                        resp_meta = getattr(llm_out, "response_metadata", None) or {}
                        tok_usage = resp_meta.get("token_usage") or {}
                        if isinstance(tok_usage, dict):
                            inp = int(tok_usage.get("prompt_tokens") or 0)
                            out = int(tok_usage.get("completion_tokens") or 0)
                            tot = int(tok_usage.get("total_tokens") or (inp + out))
                            total_input_tokens += inp
                            total_output_tokens += out
                            total_tokens += tot

                elif kind == "on_chain_end":
                    output = ev.get("data", {}).get("output") or {}
                    if isinstance(output, dict):
                        if name == "contextualizer" and output.get("route_tier"):
                            route_tier = output["route_tier"]
                            yield _sse_event(
                                "status",
                                {"message": f"Selected {route_tier} execution path."},
                            )
                        if name == "visualizer" and output.get("visual_spec"):
                            spec = output["visual_spec"]
                            if spec.get("type") and spec.get("type") != "none":
                                final_visual = spec
                                yield _sse_event("visual", spec)
                        if name == "tool_executor":
                            if output.get("citations"):
                                final_citations = output["citations"]
                            if output.get("visual_spec") and output["visual_spec"].get("type") != "none":
                                final_visual = output["visual_spec"]
                                yield _sse_event("visual", final_visual)

            full_answer = "".join(full_answer_chunks)
            # Only emit citations that the synthesizer actually referenced in its grounded answer
            emitted_citations = [
                c
                for c in final_citations
                if c.get("doc_name") and c["doc_name"].lower() in full_answer.lower()
            ]
            if emitted_citations:
                yield _sse_event("citation", {"citations": emitted_citations})

            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            _save_assistant_msg(
                app_engine=app_engine,
                thread_id=body.thread_id,
                content=full_answer,
                execution_path=route_tier,
                citations=emitted_citations,
                visual_spec=final_visual,
                latency_ms=latency_ms,
            )

            yield _sse_event(
                "done",
                {
                    "conversation_id": body.thread_id,
                    "usage": {
                        "input_tokens": total_input_tokens,
                        "output_tokens": total_output_tokens,
                        "total_tokens": total_tokens,
                    },
                },
            )
        except Exception as exc:
            logger.error("chat_stream_failed", thread_id=body.thread_id, error=str(exc))
            yield _sse_event("error", {"message": str(exc)})
            yield _sse_event(
                "done",
                {
                    "conversation_id": body.thread_id,
                    "usage": {
                        "input_tokens": total_input_tokens,
                        "output_tokens": total_output_tokens,
                        "total_tokens": total_tokens,
                    },
                },
            )

    return EventSourceResponse(event_generator())
