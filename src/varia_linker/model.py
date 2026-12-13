"""Encoder + message passing + per-node relevance head.

GNN layers are written in plain torch (mean aggregation) to avoid a torch-geometric install;
switch to GAT if attention over neighbours helps.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from varia_linker.graph import LinkerGraph


class MeanGraphLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_proj = nn.Linear(dim, dim)
        self.neigh_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=1, keepdim=True).clamp(min=1.0)
        neighbours = adjacency @ h / degree
        return torch.as_tensor(
            self.norm(h + torch.relu(self.self_proj(h) + self.neigh_proj(neighbours)))
        )


class GraphLinker(nn.Module):
    def __init__(self, encoder_name: str, n_graph_layers: int = 2) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name)
        dim = int(self.encoder.config.hidden_size)
        self.layers = nn.ModuleList(MeanGraphLayer(dim) for _ in range(n_graph_layers))
        self.head = nn.Linear(dim, 1)

    def encode_pairs(self, question: str, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            [question] * len(texts), texts, padding=True, truncation=True, return_tensors="pt"
        )
        out = self.encoder(**batch).last_hidden_state[:, 0]
        return torch.as_tensor(out)

    def forward(self, question: str, graph: LinkerGraph) -> torch.Tensor:
        h = self.encode_pairs(question, graph.node_texts)
        n = len(graph.node_ids)
        adjacency = torch.zeros(n, n)
        for a, b in graph.edges:
            adjacency[a, b] = adjacency[b, a] = 1.0
        for layer in self.layers:
            h = layer(h, adjacency)
        return torch.as_tensor(self.head(h).squeeze(-1))
