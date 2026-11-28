"""
DSQ (Gong et al., "Differentiable Soft Quantization: Bridging Full-Precision and Low-Bit Neural Networks",
ICCV 2019), on the shared quantizer (base.py).

The paper (Eq. 3-8): the clipping range is split into 2^b - 1 intervals P_i of width D; on P_i,
  phi(x) = s tanh(k (x - m_i)),   m_i = l + (i + 0.5) D (the midpoint between two levels),
  s = 1 / (1 - alpha),   k = log(2 / alpha - 1) / D,
and Q_S(x) = l + D (i + (phi(x) + 1) / 2). Algorithm 1 (step 3) quantizes with sgn(phi), so the training forward
is the hard quantized value; the backward goes through phi (sgn passes the gradient unchanged).

On the shared grid x = (L - 1) x_n (D = 1, levels at the integers) this is
  forward:  exact rounding, the same x_q as every other method (sgn(phi) >= 0 exactly when x is past m_i)
  backward: dx_q/dx = (s K / 2) sech^2(K (x - m_i)),  K = log(2 / alpha - 1)
            steepest at the midpoint between two levels, flattest at the levels, mean slope 1 over every
            interval (like the STE); alpha -> 0.5 flattens it towards slope ~1, small alpha sharpens it.
alpha also gets its gradient through phi (paper Eq. 10).

Implemented as one autograd function (_DSQRound): the value is exactly the rounded one, the gradients (for x_n
and alpha) are those of the soft curve Q_S (soft_quantize, which the tests use as the reference).

Where this differs from the paper, so that every method shares the same quantizer and clipping treatment:
  - the output is the shared one (weights 2 (x_q - 0.5), activations x_q, and the layer's learned output scale),
    not the value dequantized back to [l, u]; l and u are learned like for every method (Adam, --lr-q), with the
    gradient of the shared normalization in place of the paper's Eq. 11-12;
  - alpha: one per quantizer (weights and activations of every layer separately, as the paper's Table 2 shows),
    initialized to 0.2 (paper 4.2.3), learned with its own Adam rate (the paper gives none) or kept fixed, and
    kept in [ALPHA_MIN, ALPHA_MAX] by clamping after every optimizer step (paper: "limit it to a reasonable
    range of (0, 0.5)"; the L2 bound of its Eq. 9 has no value for lambda, so only the range is enforced).
The unofficial DSQ code (reference/DSQ_unofficial) is not followed: it quantizes between each tensor's own min
and max instead of l and u.
"""

import math

import torch
import torch.nn as nn

from piecewise_nonlinearity.quantizers.base import round_levels

ALPHA_MIN = 0.01  # steepest slope s K / 2 = 2.67 at the midpoint, 0.05 at the levels
ALPHA_MAX = 0.499  # just below the paper's 0.5 (where K = log 3 and the slopes are 1.10 and 0.82)
ALPHA_MODES = ("learned", "fixed")


def dsq_slopes(alpha):
    """(slope at the midpoint between two levels, slope at a level) of DSQ's backward, on the grid."""
    k = math.log(2.0 / alpha - 1.0)
    s = 1.0 / (1.0 - alpha)
    return s * k / 2.0, s * k / 2.0 * alpha * (2.0 - alpha)  # sech^2(K/2) = 1 - (1 - alpha)^2


def soft_quantize(x_n, levels, alpha):
    """DSQ's soft value Q_S on the shared grid, in [0, 1]: the interval index plus (phi + 1) / 2."""
    x = x_n * (levels - 1)
    i = torch.floor(x).clamp(max=levels - 2).detach()
    k = torch.log(2.0 / alpha - 1.0)
    s = 1.0 / (1.0 - alpha)
    phi = s * torch.tanh(k * (x - i - 0.5))
    return (i + (phi + 1.0) / 2.0) / (levels - 1)


class _DSQRound(torch.autograd.Function):
    """Exact rounding forward; backward the analytic derivatives of soft_quantize (the same gradients as
    autograd through it, tests/test_ewgs_dsq.py checks it), for x_n and for alpha. One fused function instead
    of autograd through ~10 elementwise operations: faster and lighter on memory."""

    @staticmethod
    def forward(ctx, x_n, levels, alpha):
        x = x_n * (levels - 1)
        t = x - torch.floor(x).clamp(max=levels - 2) - 0.5  # position in the interval, in [-0.5, 0.5]
        k = torch.log(2.0 / alpha - 1.0)
        th = torch.tanh(k * t)
        ctx.levels = levels
        ctx.save_for_backward(t, th, alpha)
        return torch.round(x) / (levels - 1)

    @staticmethod
    def backward(ctx, g):
        t, th, alpha = ctx.saved_tensors
        k = torch.log(2.0 / alpha - 1.0)
        s = 1.0 / (1.0 - alpha)
        sech2 = 1.0 - th * th
        g_x = g * (0.5 * s * k) * sech2  # d soft / d x_n
        g_alpha = None
        if ctx.needs_input_grad[2]:  # d soft / d alpha = (s^2 th + s sech^2 t dK/dalpha) / (2 (L - 1))
            dk = -2.0 / (alpha * (2.0 - alpha))
            g_alpha = (g * (s * s * th + s * sech2 * t * dk)).sum() / (2.0 * (ctx.levels - 1))
        return g_x, None, g_alpha


class DSQ(nn.Module):
    """The DSQ discretizer of one quantizer. alpha is a parameter (mode "learned") or a buffer ("fixed")."""

    def __init__(self, alpha=0.2, mode="learned"):
        super().__init__()
        if mode not in ALPHA_MODES:
            raise ValueError(f"mode must be one of {ALPHA_MODES}, got {mode!r}")
        if not ALPHA_MIN <= alpha <= ALPHA_MAX:
            raise ValueError(f"alpha must be in [{ALPHA_MIN}, {ALPHA_MAX}], got {alpha}")
        self.mode = mode
        value = torch.tensor(float(alpha))
        if mode == "learned":
            self.alpha = nn.Parameter(value)
        else:
            self.register_buffer("alpha", value)

    def forward(self, x_n, levels, hard=False):
        if hard:
            return round_levels(x_n, levels)
        return _DSQRound.apply(x_n, levels, self.alpha.to(x_n.dtype))

    @torch.no_grad()
    def clamp_(self):
        self.alpha.clamp_(ALPHA_MIN, ALPHA_MAX)

    def extra_repr(self):
        return f"alpha={float(self.alpha):.3g}, mode={self.mode}"


def dsq_discretizers(model):
    """Every DSQ discretizer of the model, in model order (layer by layer: weights, then activations)."""
    return [m for m in model.modules() if isinstance(m, DSQ)]


def clamp_alphas(model):
    for d in dsq_discretizers(model):
        d.clamp_()
