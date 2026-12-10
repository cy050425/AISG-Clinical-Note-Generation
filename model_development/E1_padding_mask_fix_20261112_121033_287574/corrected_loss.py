"""E1 only: installed MLX-LM 0.32.2 default_loss with exclusive upper bound.
The single mathematical change is steps < lengths[:, 1:] (formerly <=).
No Chat Template, cache, tokenizer, optimizer or model changes.
"""
import mlx.core as mx
import mlx.nn as nn

def corrected_loss(model, batch, lengths):
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    ce = ce.astype(mx.float32).sum() / ntoks
    return ce, ntoks
