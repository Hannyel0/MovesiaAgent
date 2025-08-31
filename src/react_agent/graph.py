"""Define a custom Reasoning and Action agent.

Works with a chat model with tool calling support.
"""

from dataclasses import asdict
import uuid
from datetime import UTC, datetime
from typing import Dict, List, Literal, cast

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.graph.ui import AnyUIMessage, ui_message_reducer, push_ui_message, delete_ui_message

from react_agent.context import Context
from react_agent.state import InputState, State, Plan, PlanStep
from react_agent.tools import TOOLS
from react_agent.utils import load_chat_model
from react_agent import prompts

# Pydantic schema for structured output
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal

class PlanStepOut(BaseModel):
    id: str = Field(..., description="Stable ID for the step")
    title: str
    rationale: str
    tool: Optional[str] = None
    inputs: Optional[Dict[str, Any]] = None
    success_criteria: List[str]
    status: Literal["todo","in_progress","done","blocked"] = "todo"

class PlanOut(BaseModel):
    objective: str
    steps: List[PlanStepOut]
    risks: List[str] = []

# Define the function that calls the model

def plan_system_message(plan: Plan, i: int) -> SystemMessage:
    current = plan.steps[i] if i < len(plan.steps) else None
    instructions = [
        "Follow the approved plan step-by-step.",
        "You may use other tools only if strictly necessary.",
        "If a step fails or is impossible, propose a minimal re-plan."
    ]
    if current:
        instructions.append(
            f"Current step [{i+1}/{len(plan.steps)}]: {current.title} | Tool={current.tool!r}"
        )
        if current.inputs:
            instructions.append(f"Expected inputs: {current.inputs}")
    return SystemMessage(content="\n".join(instructions))


async def call_model(
    state: State, runtime: Runtime[Context]
) -> Dict[str, List[AIMessage]]:
    """Call the LLM powering our "agent".

    This function prepares the prompt, initializes the model, and processes the response.

    Args:
        state (State): The current state of the conversation.
        config (RunnableConfig): Configuration for the model run.

    Returns:
        dict: A dictionary containing the model's response message.
    """
    # Initialize the model with tool binding. Change the model or add more tools here.
    model = load_chat_model(runtime.context.model).bind_tools(TOOLS)

    # Build message list
    msgs = []
    if state.plan is not None:
        msgs.append(plan_system_message(state.plan, state.current_step_idx))
    
    # Format the system prompt. Customize this to change the agent's behavior.
    system_message = runtime.context.system_prompt.format(
        system_time=datetime.now(tz=UTC).isoformat()
    )
    msgs.extend([{"role": "system", "content": system_message}, *state.messages])

    # Get the model's response
    response = cast(
        AIMessage,
        await model.ainvoke(msgs),
    )

    # Handle the case when it's the last step and the model still wants to use a tool
    if state.is_last_step and response.tool_calls:
        return {
            "messages": [
                AIMessage(
                    id=response.id,
                    content="Sorry, I could not find an answer to your question in the specified number of steps.",
                )
            ]
        }

    # Return the model's response as a list to be added to existing messages
    return {"messages": [response]}


async def plan(state: State, runtime: Runtime[Context]) -> Dict:
    """Create a structured plan and post it as a UI message."""
    model = load_chat_model(runtime.context.model)
    planner = model.with_structured_output(PlanOut)

    tool_names = ", ".join(getattr(t, "__name__", repr(t)) for t in TOOLS)
    system = SystemMessage(
        content=prompts.PLAN_PROMPT.format(tool_names=tool_names)
    )

    # We let the planner see the conversation so far.
    plan_obj: PlanOut = await planner.ainvoke([system, *state.messages])

    # Convert into our dataclasses for the agent's internal state
    steps = [
        PlanStep(
            id=s.id, title=s.title, rationale=s.rationale,
            tool=s.tool, inputs=s.inputs, success_criteria=s.success_criteria,
            status=s.status
        )
        for s in plan_obj.steps
    ]
    plan_dc = Plan(objective=plan_obj.objective, steps=steps, risks=plan_obj.risks)

    # Push a single Generative-UI message we can keep updating
    ui = push_ui_message(
        "plan",  # UI component key you'll register on the client (e.g., PlanCard)
        {
            "objective": plan_dc.objective,
            "steps": [asdict(s) for s in steps],
            "risks": plan_dc.risks,
            "status": "ready"
        },
    )
    return {"plan": plan_dc, "current_step_idx": 0, "plan_ui_id": ui["id"]}


def update_plan_progress(state: State, runtime: Runtime[Context]) -> Dict:
    
    if not state.plan or state.current_step_idx >= len(state.plan.steps):
        return {}

    step = state.plan.steps[state.current_step_idx]

    # Heuristic: if the last AI message requested tools and ToolNode executed them,
    # we mark the step done; you can refine this to parse ToolMessages & results.
    step.status = "done"

    # Update UI card
    if state.plan_ui_id:
        push_ui_message(
            "plan",
            {"steps": [asdict(s) for s in state.plan.steps]},
            id=state.plan_ui_id,
            merge=True,
        )

    return {"current_step_idx": state.current_step_idx + 1}


def should_replan(state: State) -> Literal["replan", "continue", "__end__"]:
    if not state.plan or not state.plan.steps:
        return "replan"
    i = state.current_step_idx
    if i >= len(state.plan.steps):
        return "__end__"
    # if current step got blocked by your logic, trigger re-plan
    if state.plan.steps[i].status == "blocked":
        return "replan"
    return "continue"


# Define a new graph

def route_model_output(state: State) -> Literal["__end__", "tools"]:
    """Determine the next node based on the model's output.

    This function checks if the model's last message contains tool calls.

    Args:
        state (State): The current state of the conversation.

    Returns:
        str: The name of the next node to call ("__end__" or "tools").
    """
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(
            f"Expected AIMessage in output edges, but got {type(last_message).__name__}"
        )
    # If there is no tool call, then we respond on __end__
    if not last_message.tool_calls:
        return END
    # Otherwise we execute the requested actions
    return "tools"


builder = StateGraph(State, input_schema=InputState, context_schema=Context)

# NEW
builder.add_node("plan", plan)
builder.add_node("update_plan_progress", update_plan_progress)

# (your existing nodes)
builder.add_node("call_model", call_model)
builder.add_node("tools", ToolNode(TOOLS))

# Start by planning
builder.add_edge(START, "plan")

# After planning, proceed into your normal loop
builder.add_edge("plan", "call_model")

# Your existing conditional routing after call_model
builder.add_conditional_edges(
    "call_model",
    route_model_output,  # your function deciding: -> "tools" or -> "end"
)

# After tools run, mark progress then return to model
builder.add_edge("tools", "update_plan_progress")
builder.add_conditional_edges(
    "update_plan_progress",
    should_replan,
    {"replan": "plan", "continue": "call_model", "__end__": END},
)


# Compile the builder into an executable graph
graph = builder.compile(name="ReAct Agent with Planning")
