from __future__ import annotations

from varia_common.graphs import Column, ForeignKey, SchemaGraph, Table, TableKind

from varia_linker.graph import build_linker_graph
from varia_linker.metrics import recall_at_k


def test_linker_graph_edges() -> None:
    schema = SchemaGraph(
        tables=(
            Table(
                name="fct_sales",
                kind=TableKind.FACT,
                columns=(Column(name="region_id", dtype="VARCHAR"),),
            ),
            Table(
                name="dim_region",
                kind=TableKind.DIMENSION,
                columns=(Column(name="region_id", dtype="VARCHAR"),),
            ),
        ),
        foreign_keys=(
            ForeignKey(
                from_table="fct_sales",
                from_column="region_id",
                to_table="dim_region",
                to_column="region_id",
            ),
        ),
    )
    graph = build_linker_graph(schema)
    assert graph.node_ids == [
        "fct_sales",
        "fct_sales.region_id",
        "dim_region",
        "dim_region.region_id",
    ]
    assert (1, 3) in graph.edges


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5
