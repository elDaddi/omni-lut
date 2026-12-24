"""End-to-end tuning of the W4 scales with the 4-bit codes held fixed.

The fit in compensate.py looks at one layer at a time and counts an error at
every output of a layer the same. How much an error matters for what the model
says differs a lot between outputs and layers. This optional last step
(w_tune > 0) therefore looks at the whole model: it keeps every 4-bit code and
moves only the scales (zp, alpha) so that the next-token distribution of the
quantized model comes closer to that of the original FP16 model,

    minimise  KL( p_FP16 || p_W4 )   over (zp, alpha) of all layers,

on w_tune windows of the calibration text (WikiText-2 train). The target is
the original model's own output, not the text, so the step pulls the model back
to where it was and does not train it on the calibration text.

What is stored does not change: the same bits, one (zp, alpha) set per input
channel and output block. Only the values of the scales differ, so the hardware
is not affected. Fitting only the scales after the codes are fixed is a known
last step of quantization methods (e.g. EfficientQAT); written from the
equations, no code copied.

With W[i, j] = zp_j + sum_b s_ijb alpha_jb the chain rule gives

    dL/dzp_j = sum_i dL/dW[i, j],     dL/dalpha_jb = sum_i s_ijb dL/dW[i, j],

so the gradient of each weight matrix is reduced to these few numbers as soon
as it is computed and is then dropped. Steps are Adam steps relative to the
size of the channel's scales (w_tune_lr = 0.001: about 0.1 % per step).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .binary_coding import optimal_encode, sign_table


class ScaleLayer:
    """Codes and scales of one linear layer: sets R = inputs x blocks, each
    with G outputs."""

    def __init__(self, module, q, zp, alpha):
        self.module = module
        self.N, self.K = q.shape
        self.zp, self.alpha = zp.reshape(-1).clone(), alpha.reshape(zp.numel(), -1).clone()
        R, b = self.alpha.shape
        self.S = sign_table(b, q.device)
        power = 2 ** torch.arange(b - 1, -1, -1, device=q.device)
        x = q.T.reshape(R, self.N * self.K // R)
        self.codes = torch.cat([          # row of S for every weight
            ((optimal_encode(xs, z, a) > 0) * power).sum(-1).to(torch.uint8)
            for xs, z, a in zip(x.split(512), self.zp.split(512), self.alpha.split(512))])
        self.unit = self.alpha.abs().amax(1).clamp(min=1e-8)
        self.d_zp = torch.zeros_like(self.zp)          # what is tuned, in units of `unit`
        self.d_alpha = torch.zeros_like(self.alpha)
        self.zero_grad()

    def zero_grad(self):
        self.d_zp.grad = torch.zeros_like(self.d_zp)
        self.d_alpha.grad = torch.zeros_like(self.d_alpha)

    def scales(self):
        return (self.zp + self.unit * self.d_zp,
                self.alpha + self.unit[:, None] * self.d_alpha)

    def weight(self):
        zp, alpha = self.scales()
        levels = zp[:, None] + alpha @ self.S.T
        return levels.gather(1, self.codes.long()).reshape(self.K, self.N).T

    def write(self):
        self.module.weight.data.copy_(self.weight())

    def take_grad(self, p):
        """Reduce the weight gradient to the scales' gradients and drop it."""
        g = p.grad.T.reshape(self.codes.shape).float()
        p.grad = None
        per_level = torch.zeros(len(g), len(self.S), device=g.device)
        per_level.scatter_add_(1, self.codes.long(), g)
        self.d_zp.grad += self.unit * per_level.sum(1)
        self.d_alpha.grad += self.unit[:, None] * (per_level @ self.S)


def kl_to_teacher(student_logits, teacher_logits):
    """Mean over the tokens of KL(teacher || student)."""
    s = F.log_softmax(student_logits.float(), -1)
    t = F.log_softmax(teacher_logits.float(), -1)
    return F.kl_div(s, t, reduction="none", log_target=True).sum(-1).mean()


def tune_scales(model, teacher, blocks, layers: list[ScaleLayer], windows, lr: float,
                accum: int = 1, verbose: bool = True) -> dict:
    """Tune the scales of `layers` in place, `accum` windows per step."""
    t0 = time.time()
    device = next(model.parameters()).device
    fp16 = next(model.parameters()).dtype == torch.float16
    wanted = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    hooks, forwards = [], []
    for layer in layers:
        p = layer.module.weight
        p.requires_grad_(True)
        hooks.append(p.register_post_accumulate_grad_hook(layer.take_grad))
    for block in blocks:                  # recompute activations block by block to save memory
        forwards.append(block.forward)
        block.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(block.forward)
    params = [t for layer in layers for t in (layer.d_zp, layer.d_alpha)]
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.99))
    steps = max(1, len(windows) // accum)
    warm = max(1, steps // 10)
    scale, skipped, history = (2.0 ** 12 if fp16 else 1.0), 0, []
    try:
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * (min(1.0, (step + 1) / warm)
                                * 0.5 * (1 + math.cos(math.pi * step / steps)))
            for layer in layers:
                layer.zero_grad()
            loss_sum = 0.0
            for ids in windows[step * accum:(step + 1) * accum]:
                ids = ids.to(device)
                with torch.no_grad():
                    target = teacher(ids, use_cache=False).logits
                with torch.enable_grad():
                    loss = kl_to_teacher(model(ids, use_cache=False).logits, target)
                    (loss * scale / accum).backward()
                loss_sum += loss.item() / accum
            history.append(loss_sum)
            if all(torch.isfinite(t.grad).all() for t in params):
                for t in params:
                    t.grad /= scale
                opt.step()
                for layer in layers:
                    layer.write()
            else:                         # FP16 overflow: skip the step, scale the loss less
                skipped += 1
                scale /= 4
            if verbose and (step + 1) % max(1, steps // 8) == 0:
                print(f"  scale tuning: step {step + 1}/{steps}, KL to FP16 {loss_sum:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        for block, f in zip(blocks, forwards):
            block.forward = f
        for p, r in zip(model.parameters(), wanted):
            p.requires_grad_(r)
            p.grad = None
    n = max(1, steps // 8)
    return dict(tune_steps=steps, tune_skipped=skipped, tune_seconds=round(time.time() - t0, 1),
                kl_first=sum(history[:n]) / n, kl_last=sum(history[-n:]) / n)
