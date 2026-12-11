"""Baseline optimization hooks. Copy this file to recipe.py for a candidate."""

import torch
from torch import nn


def build_optimization(model):
    """Return optimizers and epoch schedulers in their update order."""
    embed_params = list(model.tokenizer.embedding_tables.parameters())
    embed_ids = {id(parameter) for parameter in embed_params}
    dense_params = [parameter for parameter in model.parameters() if id(parameter) not in embed_ids]

    embed = torch.optim.Adagrad(embed_params, lr=0.02, eps=1e-8)
    dense = torch.optim.AdamW(dense_params, lr=0.0005, betas=(0.9, 0.999), weight_decay=0.01)
    embed_schedule = torch.optim.lr_scheduler.StepLR(embed, step_size=1, gamma=0.5)
    dense_schedule = torch.optim.lr_scheduler.StepLR(dense, step_size=1, gamma=0.5)
    return [embed, dense], [embed_schedule, dense_schedule]


def training_loss(logits, targets):
    """Return a scalar loss for floating-point [batch, 1] logits and labels."""
    return nn.functional.binary_cross_entropy_with_logits(logits, targets)
