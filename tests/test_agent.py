"""
Tests for agent/agent.py — Módulo 3 (AGENT).

Tests that do NOT call the real LLM (always run):
  - test_tools_importable
  - test_agent_constructed
  - test_system_prompt_contains_routing_rules
  - test_cli_parses_positional_arg
  - test_cli_parses_prompt_flag
  - test_cli_parses_short_flag
  - test_cli_requires_query
  - test_agent_routes_to_find_duplicates_mock
  - test_agent_routes_to_search_existing_function_mock

Tests that DO call the real LLM (skipped when ANTHROPIC_API_KEY is absent):
  - test_agent_routes_duplicates
  - test_agent_routes_search
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Iterator, List, Optional
from unittest.mock import patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

# ---------------------------------------------------------------------------
# Mock outputs (plausible, fixed)
# ---------------------------------------------------------------------------

MOCK_SEARCH_RESULT = [
    {
        "id": "Foo.java::method_0::10-20",
        "name": "method_0",
        "file": "src/Foo.java",
        "start_line": 10,
        "end_line": 20,
        "score": 0.95,
    }
]

MOCK_DUPLICATES_RESULT = [
    {
        "members": ["a::m1::1-10", "a::m2::1-10"],
        "size": 2,
        "mean_similarity": 0.97,
    }
]


# ---------------------------------------------------------------------------
# FakeChatModel — a minimal BaseChatModel that replays scripted responses
# ---------------------------------------------------------------------------


class FakeChatModel(BaseChatModel):
    """Deterministic chat model that returns scripted AIMessage responses in order."""

    responses: list = []
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeChatModel":
        # Return self unchanged so create_react_agent doesn't need a real bind_tools.
        return self

    def _generate(
        self,
        messages: list,
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self.responses[self.call_count]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


# ---------------------------------------------------------------------------
# Basic import / construction tests (no API key required)
# ---------------------------------------------------------------------------


def test_tools_importable():
    """Both LangChain tools must be importable with the correct names."""
    from tools.langchain_tools import find_duplicate_functions, search_existing_function

    assert search_existing_function.name == "search_existing_function"
    assert find_duplicate_functions.name == "find_duplicate_functions"


def test_agent_constructed():
    """The agent must be constructable without invoking the LLM."""
    from agent.agent import agent

    assert agent is not None


def test_system_prompt_contains_routing_rules():
    """SYSTEM_PROMPT must reference both tools explicitly."""
    from agent.agent import SYSTEM_PROMPT

    assert "find_duplicate_functions" in SYSTEM_PROMPT
    assert "search_existing_function" in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# CLI parsing tests (no API key required)
# ---------------------------------------------------------------------------


def _make_parser() -> argparse.ArgumentParser:
    """Replicate the CLI parser from agent.agent without triggering __main__."""
    parser = argparse.ArgumentParser(
        description="Consulta al agente de deduplicación de funciones Java."
    )
    parser.add_argument("query", nargs="?", help="Consulta directa")
    parser.add_argument("--prompt", "-p", help="Prompt de búsqueda")
    return parser


def test_cli_parses_positional_arg():
    """Positional query arg is picked up correctly."""
    parser = _make_parser()
    args = parser.parse_args(["encontrá funciones duplicadas"])
    query = args.prompt or args.query
    assert query == "encontrá funciones duplicadas"


def test_cli_parses_prompt_flag():
    """--prompt flag takes precedence / works standalone."""
    parser = _make_parser()
    args = parser.parse_args(["--prompt", "una función que valida emails"])
    query = args.prompt or args.query
    assert query == "una función que valida emails"


def test_cli_parses_short_flag():
    """-p short flag is equivalent to --prompt."""
    parser = _make_parser()
    args = parser.parse_args(["-p", "valida email"])
    query = args.prompt or args.query
    assert query == "valida email"


def test_cli_requires_query():
    """When neither positional arg nor --prompt is provided, query is falsy."""
    parser = _make_parser()
    args = parser.parse_args([])
    query = args.prompt or args.query
    assert not query


# ---------------------------------------------------------------------------
# Routing tests with FakeChatModel (no real API call)
# ---------------------------------------------------------------------------


def test_agent_routes_to_find_duplicates_mock():
    """
    When the user asks for duplicates the agent should call find_duplicate_functions.
    A FakeChatModel drives the graph so no real API call is made.

    Sequence:
      LLM turn 1 → AIMessage with tool_call to find_duplicate_functions
      LLM turn 2 → final AIMessage with natural-language summary
    """
    from langchain.agents import create_agent

    from tools.langchain_tools import find_duplicate_functions, search_existing_function

    tool_call_ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "find_duplicate_functions",
                "args": {},
                "id": "call_dup_1",
                "type": "tool_call",
            }
        ],
    )
    final_ai = AIMessage(content="Se encontraron 1 cluster de duplicados.")

    fake_llm = FakeChatModel(responses=[tool_call_ai, final_ai])

    # Swap out the real tool function so no index is needed
    original_func = find_duplicate_functions.func
    find_duplicate_functions.func = lambda *a, **kw: MOCK_DUPLICATES_RESULT
    try:
        test_agent = create_agent(
            fake_llm, [search_existing_function, find_duplicate_functions]
        )
        result = test_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "encontrá funciones duplicadas en el repositorio",
                    }
                ]
            }
        )
    finally:
        find_duplicate_functions.func = original_func

    messages = result["messages"]
    tool_messages = [
        m
        for m in messages
        if hasattr(m, "name") and m.name == "find_duplicate_functions"
    ]
    assert len(tool_messages) > 0, (
        "Expected at least one ToolMessage for find_duplicate_functions, "
        f"got message types: {[type(m).__name__ for m in messages]}"
    )


def test_agent_routes_to_search_existing_function_mock():
    """
    When the user describes a function to find, the agent should call
    search_existing_function. FakeChatModel drives the graph.

    Sequence:
      LLM turn 1 → AIMessage with tool_call to search_existing_function
      LLM turn 2 → final AIMessage with natural-language summary
    """
    from langchain.agents import create_agent

    from tools.langchain_tools import find_duplicate_functions, search_existing_function

    tool_call_ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_existing_function",
                "args": {"prompt": "descargue un archivo desde una URL"},
                "id": "call_search_1",
                "type": "tool_call",
            }
        ],
    )
    final_ai = AIMessage(
        content="Encontré una función similar: method_0 en src/Foo.java (score: 0.95)."
    )

    fake_llm = FakeChatModel(responses=[tool_call_ai, final_ai])

    original_func = search_existing_function.func
    search_existing_function.func = lambda *a, **kw: MOCK_SEARCH_RESULT
    try:
        test_agent = create_agent(
            fake_llm, [search_existing_function, find_duplicate_functions]
        )
        result = test_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "buscá una función que descargue un archivo desde una URL",
                    }
                ]
            }
        )
    finally:
        search_existing_function.func = original_func

    messages = result["messages"]
    tool_messages = [
        m
        for m in messages
        if hasattr(m, "name") and m.name == "search_existing_function"
    ]
    assert len(tool_messages) > 0, (
        "Expected at least one ToolMessage for search_existing_function, "
        f"got message types: {[type(m).__name__ for m in messages]}"
    )


# ---------------------------------------------------------------------------
# Live routing tests (real LLM, skipped without API key)
# ---------------------------------------------------------------------------


def _artifacts_ready() -> bool:
    from pathlib import Path
    return Path("artifacts/faiss.index").exists()


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or not _artifacts_ready(),
    reason="ANTHROPIC_API_KEY not set or artifacts/ not built yet (run pipeline/build_index.py first)",
)
def test_agent_routes_duplicates():
    """Live test: agent must call find_duplicate_functions for a duplicates query."""
    from agent.agent import agent

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "encontrá funciones duplicadas en el repositorio",
                }
            ]
        }
    )
    tool_calls = [
        m
        for m in result["messages"]
        if hasattr(m, "name") and m.name == "find_duplicate_functions"
    ]
    assert len(tool_calls) > 0


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or not _artifacts_ready(),
    reason="ANTHROPIC_API_KEY not set or artifacts/ not built yet (run pipeline/build_index.py first)",
)
def test_agent_routes_search():
    """Live test: agent must call search_existing_function for a search query."""
    from agent.agent import agent

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "buscá una función que descargue un archivo desde una URL",
                }
            ]
        }
    )
    tool_calls = [
        m
        for m in result["messages"]
        if hasattr(m, "name") and m.name == "search_existing_function"
    ]
    assert len(tool_calls) > 0
