"""Wrappers de LangChain para las tools de búsqueda y detección de duplicados."""
from __future__ import annotations

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from tools.search_by_prompt import search_by_prompt
from tools.find_duplicates import find_duplicate_clusters


class SearchByPromptInput(BaseModel):
    prompt: str = Field(description="Descripción en lenguaje natural de la funcionalidad buscada")
    k: int = Field(default=1, description="Número de resultados a devolver")
    index_dir: str = Field(default="artifacts", description="Directorio del índice")


class FindDuplicatesInput(BaseModel):
    threshold: float = Field(
        default=0.85,
        description="Umbral mínimo de similitud coseno para considerar un par duplicado",
    )
    k: int = Field(
        default=20,
        description="Número de vecinos a consultar por función en FAISS",
    )
    min_tokens: int = Field(
        default=40,
        description="Filtra funciones con n_tokens menor que este valor",
    )
    index_dir: str = Field(
        default="artifacts",
        description="Directorio del índice persistido",
    )


search_existing_function = StructuredTool.from_function(
    func=search_by_prompt,
    name="search_existing_function",
    description=(
        "Dado un texto que describe lo que una función debería hacer, busca y devuelve "
        "la función ya existente en el repositorio que más se aproxima. "
        "Úsala para evitar reimplementar algo que ya existe."
    ),
    args_schema=SearchByPromptInput,
)

find_duplicate_functions = StructuredTool.from_function(
    func=find_duplicate_clusters,
    name="find_duplicate_functions",
    description=(
        "Analiza todo el repositorio indexado y devuelve grupos de funciones duplicadas "
        "o redundantes (semánticamente similares)."
    ),
    args_schema=FindDuplicatesInput,
)
