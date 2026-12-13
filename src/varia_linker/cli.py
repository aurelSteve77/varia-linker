"""``varia-linker`` command line."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(help="Train and evaluate the graph-aware schema linker.")


@app.command()
def train(
    bench: Path = typer.Option(..., help="varia-bench split with gold answers (JSONL)."),
    encoder: str = typer.Option("answerdotai/ModernBERT-base"),
    graph_layers: int = typer.Option(2),
    out: Path = typer.Option(Path("artifacts/linker")),
) -> None:
    """Train on varia-env labels (optionally after Spider/BIRD pre-training)."""
    raise NotImplementedError("Phase 4 of the roadmap: see docs/SPEC.md in varia-common.")


@app.command()
def evaluate(model_dir: Path, bench: Path, k: int = 20) -> None:
    """Recall@k of relevant columns, by schema size."""
    raise NotImplementedError


if __name__ == "__main__":
    app()
