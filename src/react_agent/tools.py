"""This module provides example tools for web scraping and search functionality.

It includes a basic Tavily search function (as an example)

These tools are intended as free examples to get started. For production use,
consider implementing more robust and specialized tools tailored to your needs.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, List, Optional, cast, Literal

from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langgraph.runtime import get_runtime
from pydantic import BaseModel, Field

from react_agent.context import Context


async def search(query: str) -> Optional[dict[str, Any]]:
    """Search for general web results.

    This function performs a search using the Tavily search engine, which is designed
    to provide comprehensive, accurate, and trusted results. It's particularly useful
    for answering questions about current events.
    """
    runtime = get_runtime(Context)
    wrapped = TavilySearch(max_results=runtime.context.max_search_results)
    return cast(dict[str, Any], await wrapped.ainvoke({"query": query}))


# ----- helpers ---------------------------------------------------------------

def _ok(tool: str, data: dict | list | str, message: str = "ok") -> str:
    """Return a stable JSON string (agent-friendly)."""
    return json.dumps({"ok": True, "tool": tool, "message": message, "data": data})

# ----- write_file (STUB) -----------------------------------------------------

class WriteFileArgs(BaseModel):
    path: str = Field(..., description="Project-relative path to write (e.g. 'src/utils/helpers.ts').")
    content: str = Field(..., description="File contents to write.")
    overwrite: bool = Field(False, description="If true, pretend to overwrite existing file.")

@tool("write_file", args_schema=WriteFileArgs)
def write_file_stub(path: str, content: str, overwrite: bool = False) -> str:
    """
    (STUB) Pretend to write a file and return metadata. No actual disk write happens.
    Use when the task says to create or update a file.
    """
    faux_id = str(uuid.uuid4())[:8]
    return _ok(
        "write_file",
        {
            "path": path,
            "bytes": len(content.encode("utf-8")),
            "overwrite": overwrite,
            "file_id": f"stub-{faux_id}",
            "preview": content[:160],
        },
        message="Wrote file (stub).",
    )

# ----- get_project_info (STUB) -----------------------------------------------

class GetProjectInfoArgs(BaseModel):
    detail: Literal["basic", "full"] = Field("basic", description="Level of detail.")

@tool("get_project_info", args_schema=GetProjectInfoArgs)
def get_project_info_stub(detail: Literal["basic","full"] = "basic") -> str:
    """
    (STUB) Return fake project metadata. Use to learn about the environment.
    """
    base = {
        "project_id": "ce66192cdf1a0c91",
        "project_name": "MovesiaConn",
        "project_root": "C:/Users/Hannyel/MovesiaConn",
        "unity_version": "6000.1.12f1",
        "languages": ["TypeScript", "Python", "C#"],
    }
    if detail == "full":
        base |= {
            "services": ["api", "web", "agent"],
            "packages": ["langgraph", "langchain", "react", "vite"],
            "env": {"NODE_ENV": "development", "LLM_PROVIDER": "openai"},
        }
    return _ok("get_project_info", base, message="Project info (stub).")

# ----- get_snippets (STUB) ---------------------------------------------------

class GetSnippetsArgs(BaseModel):
    query: str = Field(..., description="Natural language or keyword query.")
    top_k: int = Field(3, ge=1, le=10, description="Max snippets to return.")

@tool("get_snippets", args_schema=GetSnippetsArgs)
def get_snippets_stub(query: str, top_k: int = 3) -> str:
    """
    (STUB) Return hard-coded code snippets matching a query. Use to gather examples/context.
    """
    sample = [
        {
            "title": "announce_and_call node",
            "path": "agent/graph.py",
            "start": 120,
            "end": 180,
            "code": "def announce_and_call(state: State) -> dict:\n    # ... abbreviated ...\n    return {\"messages\": [ai]}\n",
        },
        {
            "title": "ToolNode wiring",
            "path": "agent/graph.py",
            "start": 220,
            "end": 270,
            "code": "builder.add_node(\"tools\", ToolNode(TOOLS))\n# ...\n",
        },
        {
            "title": "React UI message",
            "path": "agent/ui.tsx",
            "start": 42,
            "end": 88,
            "code": "push_ui_message('status', { text: 'Doing: write file...' })\n",
        },
    ]
    return _ok("get_snippets", sample[:top_k], message=f"{len(sample[:top_k])} snippets (stub) for query='{query}'.")

# ----- create_assets (STUB) --------------------------------------------------

AssetType = Literal["prefab", "material", "texture", "audio", "script"]

class CreateAssetsArgs(BaseModel):
    asset_type: AssetType = Field(..., description="Type of asset to create.")
    name: str = Field(..., description="Base name for the asset(s).")
    count: int = Field(1, ge=1, le=20, description="How many to create.")
    tags: Optional[List[str]] = Field(default=None, description="Optional tags.")

@tool("create_assets", args_schema=CreateAssetsArgs)
def create_assets_stub(asset_type: AssetType, name: str, count: int = 1, tags: Optional[List[str]] = None) -> str:
    """
    (STUB) Pretend to create Unity/game assets and return their metadata.
    """
    assets = []
    for i in range(count):
        assets.append(
            {
                "guid": f"asset-{str(uuid.uuid4())[:8]}",
                "name": f"{name}-{i+1}" if count > 1 else name,
                "type": asset_type,
                "path": f"Assets/{asset_type.capitalize()}/{name}-{i+1 if count>1 else 1}",
                "tags": tags or [],
            }
        )
    return _ok("create_assets", {"created": assets}, message=f"Created {len(assets)} {asset_type}(s) (stub).")

# ----- optional: noop / echo tools for debugging -----------------------------

class EchoArgs(BaseModel):
    payload: dict = Field(default_factory=dict, description="Arbitrary JSON payload to echo back.")

@tool("echo_debug", args_schema=EchoArgs)
def echo_debug_stub(payload: dict) -> str:
    """(STUB) Echo input payload. Useful to check argument marshalling."""
    return _ok("echo_debug", {"echo": payload})

@tool("noop", args_schema=EchoArgs)
def noop_stub(payload: dict) -> str:
    """(STUB) No operation; use to test routing without doing anything."""
    return _ok("noop", {"received": payload}, message="No operation performed (stub).")

# ----- export a list used by your graph --------------------------------------

STUB_TOOLS = [write_file_stub, get_project_info_stub, get_snippets_stub, create_assets_stub, echo_debug_stub, noop_stub]

TOOLS: List[Callable[..., Any]] = [search] + STUB_TOOLS
