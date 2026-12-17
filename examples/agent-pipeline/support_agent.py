"""A scripted customer-support agent for trying the agent pipeline offline.

It looks up the order in the question, refunds it if it was damaged, and
answers. A real agent would ask a model what to do next at each step.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep, AgentTask
from openagent_eval.types.tool_call import ToolCall

if TYPE_CHECKING:
    from collections.abc import Sequence

ORDERS = {
    "A100": {"status": "delivered", "damaged": True, "total": 40.0},
    "B200": {"status": "delivered", "damaged": False, "total": 15.0},
    "C300": {"status": "in transit", "damaged": False, "total": 22.5},
}


def lookup_order(order_id: str) -> dict:
    """Return the order record, or raise if there is none."""
    if order_id not in ORDERS:
        raise KeyError(f"No order {order_id}")
    return ORDERS[order_id]


async def refund(order_id: str, amount: float) -> str:
    """Pretend to refund an order."""
    return f"Refunded {amount:.2f} for {order_id}"


TOOLS = {"lookup_order": lookup_order, "refund": refund}


class SupportAgent(Agent):
    """Handles 'my order X arrived broken' style requests."""

    name = "support"
    description = "Scripted support agent that looks up and refunds orders"

    def __init__(self, refund_damaged: bool = True) -> None:
        self.refund_damaged = refund_damaged

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        match = re.search(r"\b([A-Z]\d{3})\b", task.question)
        if match is None:
            return AgentStep(answer="Please tell me your order number.")
        order_id = match.group(1)
        if not trajectory:
            return AgentStep(
                thought="Look the order up first",
                tool_call=ToolCall(
                    name="lookup_order", arguments={"order_id": order_id}
                ),
            )
        last = trajectory[-1]
        if last.tool_error is not None:
            return AgentStep(answer=f"I couldn't find order {order_id}.")
        if last.tool_call is not None and last.tool_call.name == "lookup_order":
            order = last.tool_output
            if order["damaged"] and self.refund_damaged:
                return AgentStep(
                    tool_call=ToolCall(
                        name="refund",
                        arguments={"order_id": order_id, "amount": order["total"]},
                    )
                )
            return AgentStep(answer=f"Order {order_id} is {order['status']}.")
        return AgentStep(answer=f"Order {order_id} has been refunded.")
