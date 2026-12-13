# varia-linker

Graph-aware schema linker: which tables and columns does a question need?

Part of **Varia**, a project that trains small open models to explain why a KPI deviates from its
budget, with reinforcement learning inside a real agent harness. Full specification:
[varia-common/docs/SPEC.md](https://github.com/aurelSteve77/varia-common/blob/main/docs/SPEC.md).

## What it does

A small bidirectional encoder (30-150M) scores every schema node against the question, then a
few message-passing layers along table-column and foreign-key edges refine the scores. The linker
returns a joinable sub-graph and is exposed to the agent as the `search_schema` tool.

Labels are free: the oracle SQL and the gold evidence path of every generated task say exactly
which columns were needed. Spider and BIRD provide pre-training on real schemas.

Key experiment: recall@k as a function of schema size (10 to 500 tables) for BM25, generic
embeddings, the text-only encoder and the graph-aware linker.

## Layout

```text
src/varia_linker/
├── graph.py         # SchemaGraph -> nodes, texts, edges (no torch)
├── data.py          # training examples from tasks (and Spider/BIRD, TODO)
├── model.py         # encoder + mean-aggregation graph layers + relevance head
├── metrics.py       # recall@k
└── cli.py           # varia-linker train | evaluate
```

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). Shared models come from
[varia-common](https://github.com/aurelSteve77/varia-common) through a git source.

```bash
uv sync --all-groups
uv run pytest
```

Working on `varia-common` at the same time? Keep both clones side by side and run
`uv run --with-editable ../varia-common pytest`.

## Usage

```bash
uv sync --extra onnx
uv run varia-linker train --bench ../varia-env/bench/train.jsonl
```

## Status

Scaffold. Phase 4 of the roadmap.

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
