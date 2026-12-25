"""Otimizador AdamW (separando decay vs. no_decay) e agendador Warmup + Cosine Decay."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def build_adamw_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    use_fused: bool = False,
) -> torch.optim.AdamW:
    """Cria AdamW aplicando `weight_decay` apenas em matrizes (2D+) e nunca em vetores 1D.

    Por quê? Aplicar weight decay em vetores de escala como `RMSNorm.weight` (1D)
    encolheria a normalização sem benefício. Matrizes de projeção e embeddings (2D)
    recebem weight decay normalmente.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or param.data_ptr() in seen:
            continue
        seen.add(param.data_ptr())
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, fused=use_fused)


def get_cosine_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Calcula a taxa de aprendizado (LR) no passo `step` (warmup linear + decaimento cosseno).

    - Passos `0 .. warmup_steps - 1`: sobe linearmente até `max_lr`.
    - Passos `warmup_steps .. max_steps`: desce suavemente em curva cosseno até `min_lr`.
    - Após `max_steps`: permanece em `min_lr`.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    if step >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_factor * (max_lr - min_lr)
