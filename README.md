# Movesia Agent

A sophisticated ReAct agent with structured planning capabilities built on LangGraph. This agent creates detailed execution plans, follows them step-by-step, and provides real-time progress updates through a dynamic UI.

## Features

### 🎯 **Structured Planning**
- Automatically generates detailed execution plans for complex tasks
- Breaks down objectives into actionable steps with success criteria
- Identifies potential risks and mitigation strategies

### 🔄 **Intelligent Execution**
- Follows plans step-by-step while maintaining ReAct flexibility
- Automatically tracks progress and updates step status
- Smart replanning when steps fail or become blocked

### 📊 **Real-time UI Updates**
- Live plan visualization with step-by-step progress
- Dynamic status updates (todo → in_progress → done → blocked)
- Interactive plan cards showing objectives, steps, and risks

### 🛠 **Tool Integration**
- Seamless integration with existing tools
- Tool recommendations within plan steps
- Parallel tool execution with progress tracking

## Architecture

The agent follows this execution flow:

```
START → Plan → Execute → Tools → Update Progress → Continue/Replan/End
```

### Core Components

- **`state.py`**: Defines plan structures and agent state
- **`graph.py`**: Implements the planning-enabled ReAct loop
- **Planning System**: Creates structured plans with Pydantic schemas
- **Progress Tracking**: Monitors step completion and updates UI
- **Smart Routing**: Decides when to replan vs continue execution

## Getting Started

### Prerequisites

- Python 3.8+
- LangGraph Studio (recommended)
- API keys for your chosen LLM provider

### Installation

1. **Clone and setup environment**:
```bash
git clone <repository-url>
cd react-agent
cp .env.example .env
```

2. **Configure API keys** in `.env`:
```bash
# Choose your provider
ANTHROPIC_API_KEY=your-anthropic-key
# OR
OPENAI_API_KEY=your-openai-key

# For search functionality
TAVILY_API_KEY=your-tavily-key
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Usage

#### With LangGraph Studio
1. Open the project folder in LangGraph Studio
2. Configure your model in the runtime context
3. Start a conversation - the agent will automatically create a plan

#### Programmatic Usage
```python
from react_agent.graph import graph
from react_agent.state import InputState

# Initialize with a user query
initial_state = InputState(messages=[{"role": "user", "content": "Help me analyze website performance"}])

# Run the agent
result = await graph.ainvoke(initial_state)
```

## Plan Structure

The agent creates structured plans with:

```python
@dataclass
class PlanStep:
    id: str                    # Unique identifier
    title: str                 # Step description
    rationale: str            # Why this step is needed
    tool: Optional[str]       # Recommended tool
    inputs: Optional[Dict]    # Expected inputs
    success_criteria: List[str] # How to measure success
    status: PlanStatus        # Current status

@dataclass
class Plan:
    objective: str            # Main goal
    steps: List[PlanStep]     # Execution steps
    risks: List[str]          # Potential issues
```

## Customization

### Adding New Tools
Add tools to `src/react_agent/tools.py`:

```python
@tool
def my_custom_tool(input: str) -> str:
    """Description of what the tool does."""
    # Tool implementation
    return result
```

### Modifying Planning Prompts
Update planning behavior in `src/react_agent/prompts.py`:

```python
PLAN_PROMPT = """
Create a detailed plan for: {objective}
Available tools: {tool_names}
...
"""
```

### Custom Plan Logic
Extend planning logic in `graph.py`:

```python
def should_replan(state: State) -> Literal["replan", "continue", "__end__"]:
    # Add custom replanning conditions
    if custom_condition:
        return "replan"
    return "continue"
```

## Configuration

### Model Selection
Configure via runtime context:
- `anthropic/claude-3-5-sonnet-20240620` (default)
- `openai/gpt-4-turbo-preview`
- Any compatible chat model

### Planning Behavior
- **Auto-planning**: Every conversation starts with plan creation
- **Progress tracking**: Steps marked complete after tool execution
- **Smart replanning**: Triggered by blocked steps or failures

## Development

### Project Structure
```
src/react_agent/
├── __init__.py
├── context.py          # Runtime context
├── graph.py           # Main agent graph with planning
├── state.py           # State and plan definitions
├── tools.py           # Available tools
├── utils.py           # Utilities
└── prompts.py         # System prompts
```

### Key Features
- **Hot reload**: Changes apply automatically in Studio
- **State debugging**: Edit and rerun from any point
- **Thread management**: Multiple conversation threads
- **LangSmith integration**: Advanced tracing and collaboration

## Examples

### Simple Task
```
User: "Find information about Python async programming"
Agent: Creates plan → Searches → Summarizes → Provides comprehensive answer
```

### Complex Workflow
```
User: "Analyze competitor websites and create a report"
Agent: Plans multi-step analysis → Gathers data → Processes → Generates report
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Implement changes with tests
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Support

- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
- **Documentation**: [LangGraph Docs](https://langchain-ai.github.io/langgraph/)

---

Built with ❤️ using [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain)