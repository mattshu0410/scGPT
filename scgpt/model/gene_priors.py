from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class GenePriorEncoder(nn.Module):
    """Frozen per-gene prior table + learnable projection to d_model.

    The table is registered as a buffer so finetuning never disturbs the
    upstream embedding model (e.g. ESM2). Only the projection trains, which
    sets how strongly the prior contributes to the gene-token representation.
    """

    def __init__(
        self,
        embedding_table: torch.Tensor,
        d_model: int,
    ) -> None:
        super().__init__()
        if embedding_table.dim() != 2:
            raise ValueError(
                f"embedding_table must be 2-D [num_genes, prior_dim], "
                f"got shape {tuple(embedding_table.shape)}"
            )
        self.register_buffer("table", embedding_table.contiguous())
        self.proj = nn.Linear(embedding_table.shape[-1], d_model)

    @classmethod
    def from_safetensors(
        cls,
        path: Path | str,
        d_model: int,
        *,
        key: str = "embeddings",
    ) -> "GenePriorEncoder":
        # Lazy import: keeps scgpt importable without safetensors when the
        # gene-prior path isn't used.
        from safetensors.torch import load_file

        tensors = load_file(str(path))
        if key not in tensors:
            raise KeyError(
                f"{path} does not contain key {key!r}; "
                f"available keys: {sorted(tensors)}"
            )
        return cls(embedding_table=tensors[key], d_model=d_model)

    def forward(self, gene_ids: torch.Tensor) -> torch.Tensor:
        # gene_ids: (batch, seq_len) → (batch, seq_len, d_model)
        return self.proj(self.table[gene_ids])
