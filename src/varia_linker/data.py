"""Training examples. Labels are free: oracle SQL columns and evidence paths of each task."""

from __future__ import annotations

from dataclasses import dataclass

from varia_common.graphs import SchemaGraph
from varia_common.task import EvidenceKind, GoldAnswer, TaskSpec


@dataclass(frozen=True)
class LinkingExample:
    question: str
    schema: SchemaGraph
    positives: frozenset[str]
    """Relevant node ids (tables and ``table.column``)."""


def example_from_task(spec: TaskSpec, gold: GoldAnswer, schema: SchemaGraph) -> LinkingExample:
    columns = {e.ref for e in gold.evidence_path if e.kind is EvidenceKind.COLUMN}
    tables = {c.split(".", maxsplit=1)[0] for c in columns}
    return LinkingExample(spec.question, schema, frozenset(columns | tables))


# TODO: example_from_spider / example_from_bird: parse the gold SQL with sqlglot to extract the
# columns it uses, for pre-training on real schemas.
