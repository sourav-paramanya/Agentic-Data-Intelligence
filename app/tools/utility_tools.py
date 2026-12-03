"""Utility tools: get_current_datetime for relative time resolution."""

import json
from datetime import UTC, datetime

from langchain_core.tools import BaseTool, tool


def make_utility_tools() -> list[BaseTool]:
    """Create utility tools."""

    @tool("get_current_datetime")
    def get_current_datetime() -> str:
        """Return current UTC & local date/time, year, quarter, and month."""
        now_utc = datetime.now(UTC)
        now_local = datetime.now()
        quarter = (now_local.month - 1) // 3 + 1
        return json.dumps(
            {
                "utc_iso": now_utc.isoformat(),
                "local_iso": now_local.isoformat(),
                "date": now_local.date().isoformat(),
                "year": now_local.year,
                "month": now_local.month,
                "quarter": f"Q{quarter}",
            }
        )

    return [get_current_datetime]
