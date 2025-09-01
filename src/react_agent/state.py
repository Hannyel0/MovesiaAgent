"""Define the state structures for the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, List, Literal, Optional, Dict, Any
from enum import Enum

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from langgraph.managed import IsLastStep
from typing_extensions import Annotated

# Import TOOLS to build enum
from react_agent.tools import TOOLS

def _tool_name(t):
    """Extract tool name from LangChain Tool or function."""
    return getattr(t, "name", getattr(t, "__name__", type(t).__name__))

TOOL_NAMES = [_tool_name(t) for t in TOOLS]

# Create ToolChoice enum dynamically
ToolChoice = Enum("ToolChoice", {"none": "none", **{n: n for n in TOOL_NAMES}})

# ----- NEW: Plan types -----
PlanStatus = Literal["todo", "in_progress", "done", "blocked"]

@dataclass
class PlanStep:
    id: str
    title: str
    rationale: str
    tool: Optional[str] = None
    inputs: Optional[Dict[str, Any]] = None
    success_criteria: List[str] = field(default_factory=list)
    status: PlanStatus = "todo"

@dataclass
class Plan:
    objective: str
    steps: List[PlanStep] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)

# ----- Your existing input + agent state -----

@dataclass
class InputState:
    """Defines the input state for the agent, representing a narrower interface to the outside world.

    This class is used to define the initial state and structure of incoming data.
    """

    messages: Annotated[Sequence[AnyMessage], add_messages] = field(
        default_factory=list
    )
    """
    Messages tracking the primary execution state of the agent.

    Typically accumulates a pattern of:
    1. HumanMessage - user input
    2. AIMessage with .tool_calls - agent picking tool(s) to use to collect information
    3. ToolMessage(s) - the responses (or errors) from the executed tools
    4. AIMessage without .tool_calls - agent responding in unstructured format to the user
    5. HumanMessage - user responds with the next conversational turn

    Steps 2-5 may repeat as needed.

    The `add_messages` annotation ensures that new messages are merged with existing ones,
    updating by ID to maintain an "append-only" state unless a message with the same ID is provided.
    """


@dataclass
class State(InputState):
    """Represents the complete state of the agent, extending InputState with additional attributes.

    This class can be used to store any information needed throughout the agent's lifecycle.
    """

    is_last_step: IsLastStep = field(default=False)
    """
    Indicates whether the current step is the last one before the graph raises an error.

    This is a 'managed' variable, controlled by the state machine rather than user code.
    It is set to 'True' when the step count reaches recursion_limit - 1.
    """

    # ----- NEW: planning fields -----
    plan: Optional[Plan] = None
    current_step_idx: int = 0
    plan_ui_id: Optional[str] = None
