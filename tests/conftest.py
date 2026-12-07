from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from agent_exposure.models import ClassifiedCall, SideEffect, Status, ToolCall
from agent_exposure.taxonomy import Rules, load_rules

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
T0 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)
_ids = count()


def make_call(
    tool: str = "noop",
    arguments: dict[str, Any] | None = None,
    *,
    status: Status = Status.OK,
    session_id: str = "s1",
    minutes: float = 0,
    human_approved: bool = False,
    call_id: str | None = None,
) -> ToolCall:
    return ToolCall(
        call_id=call_id or f"c{next(_ids)}",
        session_id=session_id,
        timestamp=T0 + timedelta(minutes=minutes),
        tool=tool,
        arguments=arguments or {},
        status=status,
        human_approved=human_approved,
    )


def classified(
    tool: str = "noop",
    arguments: dict[str, Any] | None = None,
    side_effect: SideEffect = SideEffect.READ,
    **kwargs: Any,
) -> ClassifiedCall:
    return ClassifiedCall(
        call=make_call(tool, arguments, **kwargs), side_effect=side_effect, reason="test"
    )


@pytest.fixture(scope="session")
def rules() -> Rules:
    return load_rules()
