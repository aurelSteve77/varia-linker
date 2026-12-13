"""Turn a SchemaGraph into nodes and edges for message passing (no torch dependency)."""

from __future__ import annotations

from dataclasses import dataclass

from varia_common.graphs import SchemaGraph


@dataclass(frozen=True)
class LinkerGraph:
    node_ids: list[str]
    """Tables (``fct_sales``) and columns (``fct_sales.net_amount``)."""
    node_texts: list[str]
    edges: list[tuple[int, int]]
    """Undirected edges: table-column membership and foreign keys (column-column)."""


def serialize_column(table: str, column: str, dtype: str, examples: tuple[str, ...]) -> str:
    sample = ", ".join(examples[:3])
    return f"{table}.{column} : {dtype}" + (f" ; e.g. {sample}" if sample else "")


def build_linker_graph(schema: SchemaGraph) -> LinkerGraph:
    ids: list[str] = []
    texts: list[str] = []
    edges: list[tuple[int, int]] = []
    index: dict[str, int] = {}
    for table in schema.tables:
        index[table.name] = len(ids)
        ids.append(table.name)
        texts.append(f"table {table.name} ({table.kind}) {table.description or ''}".strip())
        for column in table.columns:
            col_id = f"{table.name}.{column.name}"
            index[col_id] = len(ids)
            ids.append(col_id)
            texts.append(serialize_column(table.name, column.name, column.dtype, column.examples))
            edges.append((index[table.name], index[col_id]))
    for fk in schema.foreign_keys:
        edges.append(
            (index[f"{fk.from_table}.{fk.from_column}"], index[f"{fk.to_table}.{fk.to_column}"])
        )
    return LinkerGraph(ids, texts, edges)
