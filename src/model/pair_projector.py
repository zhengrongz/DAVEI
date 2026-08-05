"""
PairProjector: projects encoder tokens (T × in_dim) into LLM embedding
space (T × out_dim).

Architecture:
    LayerNorm(in_dim)
    → Linear(in_dim, hidden_dim)
    → GELU
    → Linear(hidden_dim, out_dim)
    → LayerNorm(out_dim)

Parameter count (default dims):
    LN(1024): 2048
    Linear(1024→4096): 4,198,400
    Linear(4096→4096): 16,781,312
    LN(4096): 8192
    Total ≈ 20.99M  (within the ~17-21M target)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class PairProjector(nn.Module):
    """Project encoder tokens into LLM embedding space.

    Parameters
    ----------
    in_dim : int
        Input feature dimension (encoder hidden dim). Default 1024 (ViT-L).
    out_dim : int
        Output feature dimension (LLM embedding dim). Default 4096.
    hidden_dim : int
        MLP hidden dimension. Default 4096.
    dtype : torch.dtype
        Parameter dtype. Default bfloat16 to match LLM.
    identity : bool
        If True, bypass LN/MLP/LN and return input unchanged.
        Used by 'learnable_direct' encoder (pure prompt tuning ablation)
        where the encoder already emits LLM-dim tokens.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        out_dim: int = 4096,
        hidden_dim: int = 4096,
        dtype: torch.dtype = torch.bfloat16,
        identity: bool = False,
        # Legacy alpha args — accepted but ignored for backward compat
        alpha_init: float = 0.0,
        alpha_mode: str = "learnable",
        alpha_max: float = 1.0,
    ):
        super().__init__()

        if identity and in_dim != out_dim:
            raise ValueError(
                f"identity=True requires in_dim == out_dim, got in_dim={in_dim}, out_dim={out_dim}"
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        # identity mode: bypass LN/MLP/LN, forward is just a pass-through.
        # Used by 'learnable_direct' encoder (pure prompt tuning ablation) where
        # the encoder itself already emits LLM-dim (out_dim) tokens.
        self.identity = identity

        if not identity:
            # MLP: LN → Linear → GELU → Linear → LN
            self.norm_in = nn.LayerNorm(in_dim, dtype=dtype)
            self.linear1 = nn.Linear(in_dim, hidden_dim, bias=True, dtype=dtype)
            self.act = nn.GELU()
            self.linear2 = nn.Linear(hidden_dim, out_dim, bias=True, dtype=dtype)
            self.norm_out = nn.LayerNorm(out_dim, dtype=dtype)

        # Standard weight initialization for linear layers (only when MLP is present).
        if not self.identity:
            self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming uniform init for linear layers, then rescale norm_out gamma."""
        nn.init.kaiming_uniform_(self.linear1.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear1.bias)
        nn.init.kaiming_uniform_(self.linear2.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear2.bias)
        with torch.no_grad():
            self.norm_out.weight.fill_(1.0)
            if self.norm_out.bias is not None:
                self.norm_out.bias.zero_()

    def forward(self, encoder_tokens: Tensor) -> Tensor:
        """Project encoder tokens into LLM embedding space.

        Parameters
        ----------
        encoder_tokens : Tensor of shape (B, T, in_dim)
            Raw encoder hidden states.

        Returns
        -------
        Tensor of shape (B, T, out_dim)
            Projected tokens.
        """
        if self.identity:
            # Pure prompt-tuning ablation: no projection needed.
            # Tokens already live in the LLM embedding space (out_dim).
            return encoder_tokens

        # Ensure dtype consistency.
        if encoder_tokens.dtype != self.norm_in.weight.dtype:
            encoder_tokens = encoder_tokens.to(self.norm_in.weight.dtype)

        x = self.norm_in(encoder_tokens)   # (B, T, in_dim)
        x = self.linear1(x)                # (B, T, hidden_dim)
        x = self.act(x)
        x = self.linear2(x)                # (B, T, out_dim)
        x = self.norm_out(x)               # (B, T, out_dim)
        return x

    # ------------------------------------------------------------------
    # Backward-compat properties (used by save_projector / load_projector)
    # ------------------------------------------------------------------

    @property
    def alpha_mode(self) -> str:
        """Legacy property — always returns 'none' (alpha removed)."""
        return "none"

    @property
    def alpha_value(self) -> float:
        """Legacy property — always returns 1.0 (no gate)."""
        return 1.0

    def extra_repr(self) -> str:
        if self.identity:
            return f"identity=True, out_dim={self.out_dim}"
        return f"in_dim={self.in_dim}, hidden_dim={self.hidden_dim}, out_dim={self.out_dim}"
