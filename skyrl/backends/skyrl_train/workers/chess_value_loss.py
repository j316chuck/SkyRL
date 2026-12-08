"""Searchless Chess value loss for the Tinker training worker."""

import torch
import torch.nn.functional as F


def chess_hl_gauss_loss(logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Return the 128-bin Gaussian cross entropy used by the source run."""
    if logits.ndim != 2 or logits.shape[1] != 128:
        raise ValueError("Chess value logits must have shape [batch, 128]")
    if values.shape != (logits.shape[0],):
        raise ValueError("Chess values must have shape [batch]")
    edges = torch.linspace(0, 1, 129, device=values.device, dtype=torch.float32)
    cumulative = torch.special.ndtr((edges - values.float().unsqueeze(-1)) / (0.75 / 128))
    masses = cumulative.diff(dim=-1)
    targets = masses / masses.sum(dim=-1, keepdim=True)
    return -(targets * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
