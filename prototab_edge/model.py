"""The K=0, four-layer temporal model for 22-field packet tables."""

import torch
from torch import Tensor, nn


class _FieldEmbedding(nn.Module):
    """Independent scalar affine maps with learned field and packet offsets."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(22, 128))
        self.bias = nn.Parameter(torch.zeros(22, 128))
        self.field = nn.Parameter(torch.empty(22, 128))
        self.time = nn.Parameter(torch.empty(20, 128))
        for parameter in (self.weight, self.field, self.time):
            nn.init.normal_(parameter, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        t = x.shape[1]
        offset = self.time[:t].reshape(1, t, 1, 128) + (self.bias + self.field)
        return x.unsqueeze(-1) * self.weight + offset


class _TemporalBlock(nn.Module):
    """Pre-norm self-attention with explicit rank-four attention tensors."""

    def __init__(self, dim: int, heads: int, width: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: Tensor) -> Tensor:
        batch, t, _ = x.shape
        return x.reshape(batch, t, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        h = self.norm1(x)
        q = self._split(self.q_proj(h))
        k = self._split(self.k_proj(h))
        v = self._split(self.v_proj(h))
        scores = (q @ k.transpose(2, 3)) * self.scale
        weights = torch.softmax(scores + attn_mask.to(scores.dtype), dim=-1)
        context = (self.dropout(weights) @ v).transpose(1, 2).reshape_as(x)
        h = x + self.dropout(self.out_proj(context))
        return h + self.dropout(self.ffn(self.norm2(h)))


class ProtoTabEdge(nn.Module):
    """Classify a batch of packet tables with field-preserving projection.

    Input x has shape [B, T, 22] with T <= window. The additive floating-point
    attn_mask has shape [B, 1, 1, T], with 0 for packets and -10000 for padding.
    The output contains raw logits of shape [B, num_classes].
    """

    def __init__(self, num_classes: int = 41, window: int = 20, dropout: float = 0.1):
        super().__init__()
        if num_classes < 1 or window < 1:
            raise ValueError("num_classes and window must be positive")
        self.num_classes = num_classes
        self.window = window
        self.embedding = _FieldEmbedding()

        # Reproduce the seeded initialization of the original depth sweep.
        # It initialized two dual-axis blocks before removing them for K=0.
        # These temporary modules are never registered or executed.
        for _ in range(4):
            _TemporalBlock(128, 4, 384, dropout)

        self.field_reduce = nn.Sequential(nn.Linear(128, 32), nn.GELU())
        self.project = nn.Sequential(nn.Linear(22 * 32, 192), nn.LayerNorm(192), nn.GELU())
        self.temporal = nn.ModuleList(_TemporalBlock(192, 6, 576, dropout) for _ in range(2))
        # Both heads are serialized in the research checkpoints. All lengths use head 1.
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(192),
                nn.Linear(192, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )
            for _ in range(2)
        )
        self.temporal.extend(_TemporalBlock(192, 6, 576, dropout) for _ in range(2))

        # The window sweep resized the original 20-packet offsets after initialization.
        if window != 20:
            time = self.embedding.time.detach()
            if window < 20:
                time = time[:window].clone()
            else:
                extra = time.new_empty(window - 20, 128).normal_(std=0.02)
                time = torch.cat((time, extra))
            self.embedding.time = nn.Parameter(time)

    def features(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        """Return one masked mean representation per flow, shape [B, 192]."""
        h = self.field_reduce(self.embedding(x))
        h = self.project(h.flatten(2))
        for block in self.temporal:
            h = block(h, attn_mask)
        valid = (1.0 + attn_mask[:, 0, 0, :] / 10000.0).to(h.dtype).unsqueeze(-1)
        return (h * valid).sum(1) / valid.sum(1).clamp_min(1.0)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        return self.heads[1](self.features(x, attn_mask))

    def macs(self) -> int:
        """Multiply-accumulates for one full window, including the active head."""
        t = self.window
        fields = t * 22 * (128 + 128 * 32 + 32 * 192)
        attention = t * (4 * 192 * 192 + 2 * t * 192)
        feedforward = t * 2 * 192 * 576
        head = 192 * 256 + 256 * self.num_classes
        return fields + len(self.temporal) * (attention + feedforward) + head
