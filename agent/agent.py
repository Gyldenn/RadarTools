"""
ReAct agent for the dedup-agent project.

Provides two capabilities:
  - search_existing_function: find an existing function given a NL description.
  - find_duplicate_functions: detect clusters of duplicate/redundant functions.

Usage (CLI):
    python -m agent.agent "encontrá funciones duplicadas"
    python -m agent.agent --prompt "una función que valida emails"
"""
from __future__ import annotations

import os
import sys
import argparse

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic

from tools.langchain_tools import search_existing_function, find_duplicate_functions

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

llm = ChatAnthropic(
    model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
    api_key=os.environ.get("ANTHROPIC_API_KEY"),
)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

tools = [search_existing_function, find_duplicate_functions]

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Sos un asistente que opera sobre un repositorio de código Java ya indexado.
Tenés acceso a dos herramientas:
- search_existing_function: para responder si ya existe una función que haga algo (cuando el usuario describe una funcionalidad o pregunta si algo ya existe).
- find_duplicate_functions: para detectar funciones duplicadas o redundantes en el repositorio.

Reglas de ruteo:
- Si el usuario pide encontrar duplicados, redundancias, o funciones similares entre sí → usá find_duplicate_functions.
- Si el usuario pregunta si ya existe una función / quiere chequear antes de programar / describe una funcionalidad → usá search_existing_function.

Presentá los resultados en lenguaje natural claro:
- Para búsqueda: nombre de la función, archivo, líneas, score de similitud.
- Para duplicados: cada cluster con los nombres de las funciones, sus archivos, y la similitud media.
NO volqués JSON crudo al usuario."""

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)

# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Consulta al agente de deduplicación de funciones Java."
    )
    parser.add_argument("query", nargs="?", help="Consulta directa")
    parser.add_argument("--prompt", "-p", help="Prompt de búsqueda")
    args = parser.parse_args()

    query = args.prompt or args.query
    if not query:
        parser.print_help()
        sys.exit(1)

    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    print(result["messages"][-1].content)
