"""
EWGS (Lee, Kim and Ham, "Network Quantization with Element-wise Gradient Scaling", CVPR 2021), on the shared
quantizer (base.py). The official CIFAR-10 code (CIFAR10/custom_modules.py, utils.py; README.md, "Reference
code") uses exactly this quantizer: the same l, u, clipping, levels, 2 (x_q - 0.5) for weights, x_q for
activations, output scale and initialization. So EWGS differs from the STE only in the backward pass:

  forward:  exact rounding, x_q = round((L - 1) x_n) / (L - 1)
  backward: g_xn = g_xq * (1 + delta * sign(g_xq) * (x_n - x_q))          (paper Eq. 4; official discretizer)

with one delta >= 0 per quantizer (weights and activations of every layer separately). delta = 0 is exactly
the STE (tests/test_ewgs_dsq.py checks it bit for bit).

delta from the Hessian (paper Eq. 8-10, official utils.update_grad_scales): delta = (Tr(H) / N) / G, H the
Hessian of the loss with respect to the quantizer's discrete values x_q, N their number, Tr(H) estimated with
Hutchinson's method (Rademacher vectors, up to 50 per quantizer, stopped at a relative change of the running
mean below 1e-3), G = 3 std of the gradient with respect to x_q ("3std", the paper's choice) or max |g| ("max",
paper Table 4). Averaged over 3 training batches, then clipped at 0. The official code starts at delta = 0 and
updates every 10 epochs on CIFAR-10, never at epoch 0; train_qat.EWGSHooks does the scheduling.

Two details differ from the official code, neither of which changes the estimate:
  - the 3 batches come from their own seeded sampler (hessian_batches), not from the training loader, so the
    order and augmentation of the training images stay the same as for every other method;
  - the BatchNorm running statistics are restored after the 3 extra forward passes, and no gradient is left
    on the parameters (the official code calls loss.backward(create_graph=True) and zeroes it later).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from piecewise_nonlinearity.quantizers.base import round_levels

G_RULES = ("3std", "max")
HUTCHINSON_MAX_ITER = 50  # official utils.trace(maxIter=50, tol=1e-3)
HUTCHINSON_TOL = 1e-3
HESSIAN_BATCHES = 3  # official update_grad_scales: "estimate trace using 3 batches"


class _EWGSRound(torch.autograd.Function):
    """Exact rounding; backward g (1 + delta sign(g) (x_n - x_q)). Written with differentiable operations, so it
    also works inside the double backward of the Hessian estimate."""

    @staticmethod
    def forward(ctx, x_n, levels, delta):
        x_q = torch.round(x_n * (levels - 1)) / (levels - 1)
        ctx.save_for_backward(x_n - x_q, delta)
        return x_q

    @staticmethod
    def backward(ctx, g):
        diff, delta = ctx.saved_tensors
        return g * (1.0 + delta * torch.sign(g) * diff), None, None


class EWGS(nn.Module):
    """The EWGS discretizer of one quantizer. `delta` is a buffer: saved with the model (so a resumed run keeps
    it), never trained by an optimizer. With capture=True the training forward keeps its output x_q in
    self.x_q, for the Hessian estimate."""

    def __init__(self, delta=0.0):
        super().__init__()
        self.register_buffer("delta", torch.tensor(float(delta)))
        self.capture = False
        self.x_q = None

    def forward(self, x_n, levels, hard=False):
        if hard:
            return round_levels(x_n, levels)
        x_q = _EWGSRound.apply(x_n, levels, self.delta.to(x_n.dtype))
        if self.capture:
            self.x_q = x_q
        return x_q

    def extra_repr(self):
        return f"delta={float(self.delta):.3g}"


def ewgs_discretizers(model):
    """Every EWGS discretizer of the model, in model order (layer by layer: weights, then activations)."""
    return [m for m in model.modules() if isinstance(m, EWGS)]


def hutchinson_trace(g, x, generator, max_iter=None, tol=None):
    """Tr(d g / d x) by Hutchinson's method, with g = dL/dx computed with create_graph=True. The stopping rule
    is the official utils.trace: stop once the running mean changes by less than `tol` relative to the
    previous mean (that test divides by previous mean + 1e-6, as in the official code). The defaults are read
    when called (HUTCHINSON_MAX_ITER, HUTCHINSON_TOL), so tests can shorten them."""
    max_iter = HUTCHINSON_MAX_ITER if max_iter is None else max_iter
    tol = HUTCHINSON_TOL if tol is None else tol
    samples, previous = [], 0.0
    for _ in range(max_iter):
        v = torch.randint(0, 2, x.shape, generator=generator, device=x.device).to(x.dtype) * 2 - 1
        (hv,) = torch.autograd.grad(g, x, grad_outputs=v, retain_graph=True)
        samples.append((hv * v).sum().item())
        mean = float(np.mean(samples))
        if abs(mean - previous) / (previous + 1e-6) < tol:
            break
        previous = mean
    return float(np.mean(samples))


def hessian_deltas(model, batches, g_rule="3std", generator=None):
    """delta for every EWGS discretizer of `model` (in model order) from the Hessian, as in the official
    update_grad_scales: per batch and quantizer (Tr(H)/N) / G, averaged over the batches, clipped at 0. The model
    is left as it was: same mode, same BatchNorm running statistics, no gradients on the parameters."""
    if g_rule not in G_RULES:
        raise ValueError(f"g_rule must be one of {G_RULES}, got {g_rule!r}")
    discs = ewgs_discretizers(model)
    if not discs:
        return []
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [{k: v.clone() for k, v in bn.state_dict().items()} for bn in bns]
    was_training = model.training
    sums, n_batches = [0.0] * len(discs), 0
    try:
        model.train()
        for d in discs:
            d.capture = True
        for x, y in batches:
            out = model(x)
            loss = F.cross_entropy(out, y)
            xs = [d.x_q for d in discs]
            if any(t is None for t in xs):
                raise RuntimeError("an EWGS quantizer did not run in the forward pass (eval mode or force_hard?)")
            gs = torch.autograd.grad(loss, xs, create_graph=True)
            for i, (g, xq) in enumerate(zip(gs, xs)):
                avg_trace = hutchinson_trace(g, xq, generator) / xq.numel()
                spread = 3.0 * g.std().item() if g_rule == "3std" else g.abs().max().item()
                sums[i] += avg_trace / spread
            n_batches += 1
            del out, loss, xs, gs
            for d in discs:
                d.x_q = None
    finally:
        for d in discs:
            d.capture, d.x_q = False, None
        for bn, state in zip(bns, saved):
            bn.load_state_dict(state)
        model.train(was_training)
    if n_batches == 0:
        raise ValueError("no batch given for the Hessian estimate")
    return [max(s / n_batches, 0.0) for s in sums]


def set_deltas(model, deltas):
    discs = ewgs_discretizers(model)
    if len(deltas) != len(discs):
        raise ValueError(f"{len(deltas)} values for {len(discs)} EWGS quantizers")
    for d, value in zip(discs, deltas):
        d.delta.fill_(float(value))


def hessian_batches(dataset, n_batches, batch_size, seed, device):
    """`n_batches` batches of `batch_size` training images drawn without replacement by a generator seeded with
    `seed`, from a dataset whose augmentation is seeded per image (datasets.get_bn_loader's). Uses no global
    random state, so the training run's data and random numbers are the same with or without the estimate."""
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(dataset), generator=g)[:n_batches * batch_size].tolist()
    out = []
    for b in range(n_batches):
        items = [dataset[i] for i in order[b * batch_size:(b + 1) * batch_size]]
        if not items:
            break
        x = torch.stack([t[0] for t in items]).to(device)
        y = torch.tensor([int(t[1]) for t in items], device=device)
        out.append((x, y))
    return out
