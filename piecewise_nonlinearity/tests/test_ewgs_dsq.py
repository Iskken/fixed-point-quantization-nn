"""
Checks for EWGS and DSQ (step 8), on the CPU:
  - EWGS with delta = 0 is the STE, bit for bit (values and gradients), and its backward is the paper's Eq. 4;
  - Hutchinson's trace is exact for a diagonal Hessian and stops by the official rule; the Hessian update
    returns one non-negative delta per quantizer and leaves the model, the training data and the global random
    state untouched; the update schedule is the official one (before epochs 11, 21, ...), optionally also
    before epoch 1;
  - DSQ's training forward is exact rounding, its gradients (for x_n and alpha) are those of the paper's soft
    curve, the curve's slope is (s K / 2) sech^2 with mean 1 over every interval, and alpha stays in its range;
  - DSQ's learned alpha gets its own optimizer group; nothing changes for the other methods;
  - smoke runs on real images (skipped without CIFAR-10 or the seed-0 float model): EWGS with delta = 0 trains
    exactly like the STE; the Hessian runs and is logged; DSQ's alpha is learned, logged and kept in range, and
    an interrupted DSQ run resumes like an uninterrupted one; all methods start from the same network;
  - run names, tuning blocks (a reference and 8 alternatives, the edge rules, the re-check) and the fresh-seed
    rows (--with), and the existing results still match the code.
"""

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from piecewise_nonlinearity import fresh_seeds, train_qat, tune
from piecewise_nonlinearity.datasets import DATA_DIR
from piecewise_nonlinearity.models.quant_layers import (discretizer_parameters, init_quantizers, quantizers,
                                                         qconv_factory, set_force_hard, split_parameters)
from piecewise_nonlinearity.models.resnet20 import ResNet20
from piecewise_nonlinearity.quantizers import dsq as dsq_lib
from piecewise_nonlinearity.quantizers import ewgs as ewgs_lib
from piecewise_nonlinearity.quantizers.base import Quantizer
from piecewise_nonlinearity.quantizers.dsq import DSQ, dsq_slopes, soft_quantize
from piecewise_nonlinearity.quantizers.ewgs import EWGS
from piecewise_nonlinearity.quantizers.ste import STE

FLOAT_MODEL = os.path.join(train_qat.HERE, "pretrained", "resnet20_cifar10_seed0.pt")
needs_data = pytest.mark.skipif(
    not (os.path.isdir(os.path.join(DATA_DIR, "cifar-10-batches-py")) and os.path.exists(FLOAT_MODEL)),
    reason="CIFAR-10 or the seed-0 float model is missing")


def quantizer(kind, disc, bits, x):
    q = Quantizer(kind, bits, disc).double()
    q.initialize(x)
    return q.train()


# ------------------------------------------------------------------------------------------------------- EWGS

@pytest.mark.parametrize("kind", ["weight", "act"])
@pytest.mark.parametrize("bits", [1, 2, 4])
def test_ewgs_with_delta_zero_is_the_ste_bit_for_bit(kind, bits):
    torch.manual_seed(0)
    x = torch.randn(4000, dtype=torch.float64)
    upstream = torch.randn(4000, dtype=torch.float64)
    outs, grads = [], []
    for disc in (STE(), EWGS(0.0)):
        xx = x.clone().requires_grad_()
        y = quantizer(kind, disc, bits, x)(xx)
        (y * upstream).sum().backward()
        outs.append(y.detach())
        grads.append(xx.grad)
    assert torch.equal(outs[0], outs[1]) and torch.equal(grads[0], grads[1])


def test_ewgs_backward_is_equation_4():
    levels, delta = 4, 0.3
    x_n = torch.rand(3000, dtype=torch.float64).requires_grad_()
    g = torch.randn(3000, dtype=torch.float64)
    y = EWGS(delta).double()(x_n, levels)
    x_q = torch.round(x_n.detach() * (levels - 1)) / (levels - 1)
    assert torch.equal(y.detach(), x_q)
    (y * g).sum().backward()
    expected = g * (1 + torch.tensor(delta, dtype=torch.float32).double() * torch.sign(g) * (x_n.detach() - x_q))
    assert torch.allclose(x_n.grad, expected, atol=1e-15)
    # gradient descent moves x_n by -g: the gradient is scaled up when that step moves x_n back towards its
    # current level x_q (sign(x_n - x_q) == sign(g)), and down when it moves x_n away, towards the next level
    towards_level = torch.sign(x_n.detach() - x_q) == torch.sign(g)
    assert torch.all(x_n.grad.abs()[towards_level] >= g.abs()[towards_level])
    assert torch.all(x_n.grad.abs()[~towards_level] <= g.abs()[~towards_level])


def test_hutchinson_trace_is_exact_for_a_diagonal_hessian_and_stops_by_the_official_rule():
    a = torch.tensor([0.5, 2.0, 3.0, -1.0], dtype=torch.float64)
    x = torch.randn(4, dtype=torch.float64, requires_grad=True)
    loss = 0.5 * (a * x * x).sum()
    (g,) = torch.autograd.grad(loss, x, create_graph=True)
    calls = []
    original = torch.autograd.grad

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    torch.autograd.grad, gen = counting, torch.Generator().manual_seed(0)
    try:
        tr = ewgs_lib.hutchinson_trace(g, x, gen)
    finally:
        torch.autograd.grad = original
    assert math.isclose(tr, a.sum().item(), rel_tol=1e-12)  # v^T H v = Tr(H) for every Rademacher v
    assert len(calls) == 2  # the second sample does not change the mean: stop (official utils.trace)


def test_hutchinson_trace_estimates_a_full_hessian():
    torch.manual_seed(0)
    m = torch.randn(30, 30, dtype=torch.float64)
    h = m @ m.T
    x = torch.randn(30, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(0.5 * x @ h @ x, x, create_graph=True)
    tr = ewgs_lib.hutchinson_trace(g, x, torch.Generator().manual_seed(1), max_iter=4000, tol=0.0)
    assert abs(tr - torch.trace(h).item()) / torch.trace(h).item() < 0.05


def tiny_ewgs_model(bits=2, delta=0.0):
    torch.manual_seed(0)
    model = ResNet20(conv_layer=qconv_factory("ewgs", bits, bits, delta=delta)).double()
    images = torch.randn(8, 3, 32, 32, dtype=torch.float64)
    init_quantizers(model, images)
    return model, [(images, torch.arange(8) % 10), (images.flip(0), torch.arange(8) % 10)]


@pytest.fixture
def short_hutchinson(monkeypatch):
    monkeypatch.setattr(ewgs_lib, "HUTCHINSON_MAX_ITER", 3)


def test_the_hessian_update_gives_one_non_negative_delta_per_quantizer_and_changes_nothing_else(short_hutchinson):
    model, batches = tiny_ewgs_model()
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    deltas = ewgs_lib.hessian_deltas(model, batches, "3std", torch.Generator().manual_seed(0))
    assert len(deltas) == len(quantizers(model)) == 36 and all(d >= 0 for d in deltas) and max(deltas) > 0
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # BatchNorm statistics and delta untouched
    assert not model.training and all(p.grad is None for p in model.parameters())
    assert torch.equal(rng, torch.get_rng_state())
    again = ewgs_lib.hessian_deltas(model, batches, "3std", torch.Generator().manual_seed(0))
    assert again == deltas  # reproducible with the same generator
    other = ewgs_lib.hessian_deltas(model, batches, "max", torch.Generator().manual_seed(0))
    assert other != deltas
    ewgs_lib.set_deltas(model, deltas)
    assert [float(d.delta) for d in ewgs_lib.ewgs_discretizers(model)] == pytest.approx(deltas)


def test_the_hessian_update_needs_the_training_forward(short_hutchinson):
    model, batches = tiny_ewgs_model()
    set_force_hard(model, True)
    with pytest.raises(RuntimeError):
        ewgs_lib.hessian_deltas(model, batches, "3std", torch.Generator().manual_seed(0))


def test_the_hessian_batches_are_seeded_and_use_no_global_random_state():
    data = [(torch.full((3, 2, 2), float(i)), i % 10) for i in range(100)]
    rng = torch.get_rng_state()
    a = ewgs_lib.hessian_batches(data, 3, 8, seed=5, device="cpu")
    assert torch.equal(rng, torch.get_rng_state())
    b = ewgs_lib.hessian_batches(data, 3, 8, seed=5, device="cpu")
    c = ewgs_lib.hessian_batches(data, 3, 8, seed=6, device="cpu")
    assert len(a) == 3 and a[0][0].shape == (8, 3, 2, 2)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a, b)) and not torch.equal(a[0][0], c[0][0])
    seen = torch.cat([x[0][:, 0, 0, 0] for x in a])
    assert seen.unique().numel() == 24  # without replacement


@pytest.mark.parametrize("every,at_start,expected", [
    (10, "no", [11, 21, 31]),  # the official code: ep % 10 == 0 and ep != 0, with 0-based epochs
    (10, "yes", [1, 11, 21, 31]),
    (5, "no", [6, 11, 16, 21, 26, 31]),
])
def test_the_hessian_schedule(every, at_start, expected):
    args = SimpleNamespace(delta=None, hessian_g="3std", hessian_every=every, hessian_at_start=at_start,
                           batch_size=8, seed=0)
    hooks = train_qat.EWGSHooks(args, None, "cpu")
    assert [e for e in range(1, 36) if hooks.due(e)] == expected
    fixed = train_qat.EWGSHooks(SimpleNamespace(**{**vars(args), "delta": 1e-3}), None, "cpu")
    assert not any(fixed.due(e) for e in range(1, 36))


# -------------------------------------------------------------------------------------------------------- DSQ

@pytest.mark.parametrize("levels", [2, 4, 16])
@pytest.mark.parametrize("alpha", [0.01, 0.2, 0.45])
def test_dsq_rounds_exactly_and_its_gradients_are_the_soft_curves(levels, alpha):
    torch.manual_seed(0)
    x = torch.rand(5000, dtype=torch.float64).requires_grad_()
    g = torch.randn(5000, dtype=torch.float64)
    disc = DSQ(alpha).double()
    y = disc(x, levels)
    assert torch.equal(y.detach(), torch.round(x.detach() * (levels - 1)) / (levels - 1))
    (y * g).sum().backward()
    x2 = x.detach().clone().requires_grad_()
    a2 = disc.alpha.detach().clone().requires_grad_()
    (soft_quantize(x2, levels, a2) * g).sum().backward()
    assert torch.allclose(x.grad, x2.grad, rtol=1e-12, atol=1e-12)
    assert torch.allclose(disc.alpha.grad, a2.grad, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.2, 0.4, 0.499])
def test_the_soft_curve_matches_the_paper_and_has_mean_slope_one(alpha):
    levels = 5
    k, s = math.log(2 / alpha - 1), 1 / (1 - alpha)
    assert math.isclose(1 - math.tanh(k / 2), alpha, rel_tol=1e-12)  # alpha = 1 - tanh(0.5 k D), Eq. 6
    grid = torch.arange(levels, dtype=torch.float64) / (levels - 1)
    a = torch.tensor(alpha, dtype=torch.float64)
    assert torch.allclose(soft_quantize(grid, levels, a), grid, atol=1e-12)  # passes through every level
    edge = (torch.arange(1, levels - 1, dtype=torch.float64)) / (levels - 1)
    assert torch.allclose(soft_quantize(edge - 1e-12, levels, a), soft_quantize(edge + 1e-12, levels, a), atol=1e-9)
    x = torch.linspace(0, 1, 400001, dtype=torch.float64)[1:-1].requires_grad_()
    soft_quantize(x, levels, a).sum().backward()
    t = x.detach() * (levels - 1)
    t = t - torch.floor(t) - 0.5
    assert torch.allclose(x.grad, s * k / 2 / torch.cosh(k * t) ** 2, rtol=1e-10)
    assert math.isclose(x.grad.mean().item(), 1.0, rel_tol=1e-4)  # mean slope 1, like the STE
    mid, at_level = dsq_slopes(alpha)
    assert math.isclose(x.grad.max().item(), mid, rel_tol=1e-6)
    assert math.isclose(x.grad.min().item(), at_level, rel_tol=1e-3)


def test_dsq_slopes_at_the_papers_initial_alpha():
    mid, at_level = dsq_slopes(0.2)
    assert round(mid, 2) == 1.37 and round(at_level, 2) == 0.49


def test_dsq_alpha_is_kept_in_range_and_fixed_alpha_is_not_a_parameter():
    learned, fixed = DSQ(0.2), DSQ(0.3, mode="fixed")
    assert [n for n, _ in learned.named_parameters()] == ["alpha"] and list(fixed.parameters()) == []
    model = nn.ModuleList([learned, fixed])
    with torch.no_grad():
        learned.alpha.fill_(0.7)
    dsq_lib.clamp_alphas(model)
    assert float(learned.alpha) == pytest.approx(dsq_lib.ALPHA_MAX)
    with torch.no_grad():
        learned.alpha.fill_(-1.0)
    dsq_lib.clamp_alphas(model)
    assert float(learned.alpha) == pytest.approx(dsq_lib.ALPHA_MIN)
    for bad in (0.0, 0.5, 0.6):
        with pytest.raises(ValueError):
            DSQ(bad)


def test_dsq_alpha_has_its_own_optimizer_group_and_the_other_methods_are_unchanged():
    def groups(method, **kw):
        model = ResNet20(conv_layer=qconv_factory(method, 2, 2, **kw))
        net, quant = split_parameters(model)
        return model, net, quant, discretizer_parameters(model)

    _, net0, quant0, disc0 = groups("ste")
    assert disc0 == [] and len(quant0) == 5 * 18  # l, u of the weights and of the activations, output scale
    for method, kw in (("piecewise", {}), ("ewgs", {}), ("dsq", {"mode": "fixed"})):
        _, net, quant, disc = groups(method, **kw)
        assert disc == [] and len(net) == len(net0) and len(quant) == len(quant0)
    model, net, quant, disc = groups("dsq")
    assert len(disc) == 36 and len(net) == len(net0) and len(quant) == len(quant0)
    ids = [{id(p) for p in x} for x in (net, quant, disc)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == len(list(model.parameters()))


@pytest.mark.parametrize("kind", ["weight", "act"])
def test_every_method_is_identical_at_test_time(kind):
    x = torch.randn(1000) * 0.7
    outs = []
    for disc in (STE(), EWGS(0.5), DSQ(0.1), DSQ(0.4, mode="fixed")):
        q = Quantizer(kind, 3, disc)
        q.initialize(x)
        outs.append(q.eval()(x))
    assert all(torch.equal(outs[0], o) for o in outs[1:])


# ----------------------------------------------------------------------------------------- train_qat.py runs

def smoke(out_dir, *args):
    return train_qat.main(["--group", "smoke", "--bits", "2/2", "--seed", "0", "--epochs", "2",
                           "--max-batches", "2", "--batch-size", "16", "--workers", "0", "--device", "cpu",
                           "--reestimate-every", "1", "--save-every", "1", "--train-eval-size", "64",
                           "--results-dir", str(out_dir / "results"), "--raw-dir", str(out_dir / "raw"),
                           "--ckpt-dir", str(out_dir / "ckpt"), *args])


@needs_data
def test_ewgs_with_delta_zero_trains_exactly_like_the_ste(tmp_path):
    ste = smoke(tmp_path, "--method", "ste")
    ewgs = smoke(tmp_path, "--method", "ewgs", "--delta", "0")
    for k in ("train_loss", "val_acc", "val_acc_reest", "train_eval_acc", "w_l", "w_u", "a_l", "a_u", "output_scale"):
        assert ewgs["history"][k] == ste["history"][k], k
    assert ewgs["history"]["delta_w"][-1] == [0.0] * 18 and ewgs["history"]["hessian_seconds"] == [None] * 3


@needs_data
def test_the_hessian_runs_on_schedule_and_is_logged(tmp_path, short_hutchinson):
    r = smoke(tmp_path, "--method", "ewgs", "--hessian-at-start", "yes", "--hessian-every", "2")
    h = r["history"]
    assert r["name"].endswith("_hess-every2-at0_e2_s0_bs16_mb2")
    assert h["hessian_seconds"][0] is None and h["hessian_seconds"][1] is not None and h["hessian_seconds"][2] is None
    assert all(d > 0 for d in h["delta_w"][1]) and all(d >= 0 for d in h["delta_a"][1])
    assert h["delta_w"][0] == [0.0] * 18  # the start: delta = 0
    assert r["config"]["hessian_g"] == "3std" and "delta" not in r["config"]  # no fixed delta


@needs_data
def test_dsq_learns_alpha_within_its_range_and_logs_it(tmp_path):
    r = smoke(tmp_path, "--method", "dsq", "--lr-alpha", "0.05")  # large, so alpha visibly moves
    h = r["history"]
    assert h["alpha_w"][0] == [0.2] * 18 and h["alpha_w"][-1] != h["alpha_w"][0]
    values = [a for side in ("alpha_w", "alpha_a") for a in h[side][-1]]
    assert all(dsq_lib.ALPHA_MIN <= a <= dsq_lib.ALPHA_MAX for a in values)
    assert h["lr_alpha"][1] == pytest.approx(0.05) and h["lr_alpha"][2] == pytest.approx(0.025)  # the cosine
    fixed = smoke(tmp_path, "--method", "dsq", "--dsq-alpha", "0.3", "--dsq-alpha-mode", "fixed")
    assert fixed["history"]["alpha_w"][-1] == [0.3] * 18 and "lr_alpha" not in fixed["history"]


@needs_data
def test_an_interrupted_dsq_run_resumes_like_an_uninterrupted_one(tmp_path):
    full = smoke(tmp_path / "a", "--method", "dsq", "--lr-alpha", "0.01")
    assert smoke(tmp_path / "b", "--method", "dsq", "--lr-alpha", "0.01", "--stop-after", "1") is None
    resumed = smoke(tmp_path / "b", "--method", "dsq", "--lr-alpha", "0.01")
    for k in ("val_acc", "alpha_w", "alpha_a", "lr_alpha"):
        assert resumed["history"][k] == full["history"][k], k
    assert np.allclose(resumed["history"]["train_loss"][1:], full["history"]["train_loss"][1:], rtol=1e-5)


@needs_data
def test_every_method_starts_from_the_same_network(tmp_path, short_hutchinson):
    starts = {m: smoke(tmp_path, "--method", m, "--epochs", "1")["start"]["val_acc_reest"]
              for m in ("ste", "ewgs", "dsq")}
    assert len(set(starts.values())) == 1


def test_run_names_contain_every_ewgs_and_dsq_setting():
    base = ["--group", "tune", "--bits", "4/4", "--epochs", "120", "--lr", "1e-3"]
    name = lambda *a: train_qat.run_name(train_qat.parse_args([*base, *a]))
    assert name("--method", "ewgs") == "ewgs_w4a4_lr1e-3_lrq1e-5_wd1e-4_hess_e120_s0"
    assert name("--method", "ewgs", "--hessian-g", "max") == "ewgs_w4a4_lr1e-3_lrq1e-5_wd1e-4_hess-max_e120_s0"
    assert name("--method", "ewgs", "--hessian-at-start", "yes") == "ewgs_w4a4_lr1e-3_lrq1e-5_wd1e-4_hess-at0_e120_s0"
    assert name("--method", "ewgs", "--delta", "3e-3") == "ewgs_w4a4_lr1e-3_lrq1e-5_wd1e-4_delta3e-3_e120_s0"
    assert name("--method", "dsq") == "dsq_w4a4_lr1e-3_lrq1e-5_wd1e-4_alpha0.2-learned-lra1e-5_e120_s0"
    assert name("--method", "dsq", "--dsq-alpha", "0.1", "--dsq-alpha-mode", "fixed") == \
        "dsq_w4a4_lr1e-3_lrq1e-5_wd1e-4_alpha0.1-fixed_e120_s0"
    for method in ("ste", "piecewise"):  # the configs of every earlier run stay as they were
        a = train_qat.parse_args([*base, "--method", method])
        assert not {*train_qat.EWGS, *train_qat.DSQ} & set(train_qat.run_settings(a))


def test_the_existing_fresh_seed_runs_still_match_the_code():
    n = 0
    for bits in ("2/2", "4/4"):
        items, _ = fresh_seeds.plan(bits)
        for it in items:
            if it["kind"] == "float" or not os.path.exists(it["result"]):
                continue
            with open(it["result"]) as f:
                assert json.load(f)["config"] == train_qat.run_settings(train_qat.parse_args(it["argv"])), it["name"]
            n += 1
    assert n > 0 or not os.path.isdir(os.path.join(train_qat.HERE, "results", "qat", "main"))


# ----------------------------------------------------------------------------------------------------- tune.py

class FakeRuns:
    """score(lr, settings) as the validation score; records every call."""

    def __init__(self, score):
        self.score, self.calls = score, []

    def __call__(self, method, bits, group, epochs, lr, settings, step):
        settings = {k: v if isinstance(v, str) else float(v) for k, v in settings.items()}
        self.calls.append((method, lr, settings, step))
        s = self.score(lr, settings)
        return {"name": f"{method}-{lr}-{sorted(settings.items())}", "lr": float(lr), "settings": settings,
                "step": step, "score": s, "val_acc_reest": s, "failed": False}


def lr_peak(lr0):
    return lambda lr: -abs(math.log(lr / lr0))


def test_ewgs_tunes_the_learning_rate_then_its_8_alternatives_then_rechecks():
    runs = FakeRuns(lambda lr, s: lr_peak(1e-3)(lr) + (1.0 if s.get("delta") == 1e-3 else 0.0))
    sel = tune.tune_block("ewgs", "4/4", 120, runs, write=False)
    steps = [c[3] for c in runs.calls]
    assert steps[:3] == ["step 1: learning rate"] * 3 and steps.count("step 2: own settings") == 8
    assert [c[1] for c in runs.calls[:3]] == list(tune.LR_GRID)
    alternatives = [c[2] for c in runs.calls if c[3] == "step 2: own settings"]
    assert alternatives == tune.METHODS["ewgs"]["cells"]
    assert {"hessian_g": "3std", "hessian_at_start": "yes"} in alternatives and {"hessian_g": "max"} in alternatives
    assert sel["chosen"] == {"lr": 1e-3, "delta": 1e-3}
    assert steps.count("step 3: learning-rate re-check") == 2 and sel["n_runs"] == 3 + 8 + 2
    for method, lr, settings, _ in runs.calls:  # every run is a valid train_qat call
        assert method == "ewgs"
        train_qat.parse_args(tune.argv_for(method, "4/4", "tune", 120, lr, settings))


def test_a_fixed_delta_at_the_end_of_its_range_is_extended():
    runs = FakeRuns(lambda lr, s: lr_peak(1e-3)(lr) + (2.0 if s.get("delta") == 3e-1 else
                                                         1.0 if s.get("delta") == 1e-1 else 0.0))
    sel = tune.tune_block("ewgs", "2/2", 120, runs, write=False)
    assert [c[2] for c in runs.calls if c[3] == "edge: own setting"] == [{"delta": 3e-1}]
    assert sel["chosen"] == {"lr": 1e-3, "delta": 3e-1}


def test_the_ewgs_reference_winning_skips_the_recheck():
    runs = FakeRuns(lambda lr, s: lr_peak(1e-3)(lr) + (1.0 if s == {"hessian_g": "3std"} else 0.0))
    sel = tune.tune_block("ewgs", "4/4", 120, runs, write=False)
    assert sel["chosen"] == {"lr": 1e-3, "hessian_g": "3std"} and sel["n_runs"] == 3 + 8


def test_an_ewgs_learning_rate_at_the_edge_of_the_grid_is_extended():
    runs = FakeRuns(lambda lr, s: lr_peak(1e-2)(lr))
    sel = tune.tune_block("ewgs", "4/4", 120, runs, write=False)
    assert [c[1] for c in runs.calls if c[3] == "edge: learning rate"] == [1e-2] and sel["chosen"]["lr"] == 1e-2


def test_dsq_tunes_its_alpha_and_extends_a_small_alpha_in_the_same_mode():
    def score(lr, s):
        bonus = {(0.1, "fixed"): 1.0, (0.05, "fixed"): 1.5}.get((s["dsq_alpha"], s["dsq_alpha_mode"]), 0.0)
        return lr_peak(1e-3)(lr) + bonus

    runs = FakeRuns(score)
    sel = tune.tune_block("dsq", "2/2", 120, runs, write=False)
    alternatives = [c[2] for c in runs.calls if c[3] == "step 2: own settings"]
    assert len(alternatives) == 8 and alternatives[0] == {**tune.DSQ_REFERENCE, "dsq_alpha": 0.1}
    assert [c[2] for c in runs.calls if c[3] == "edge: own setting"] == [{"dsq_alpha": 0.05, "dsq_alpha_mode": "fixed"}]
    assert sel["chosen"] == {"lr": 1e-3, "dsq_alpha": 0.05, "dsq_alpha_mode": "fixed"}
    for method, lr, settings, _ in runs.calls:
        a = train_qat.parse_args(tune.argv_for(method, "2/2", "tune", 120, lr, settings))
        assert (a.lr_alpha is None) == (a.dsq_alpha_mode == "fixed")


def test_ewgs_and_dsq_blocks_run_only_when_named():
    assert ("ewgs", "4/4") not in tune.blocks() and tune.blocks(method="ewgs") == [("ewgs", "2/2"), ("ewgs", "4/4")]
    assert tune.blocks("4/4", "dsq") == [("dsq", "4/4")]


# ------------------------------------------------------------------------------------------- fresh_seeds.py

def test_with_ewgs_and_dsq_the_fresh_seeds_add_their_rows_but_no_control(tmp_path, monkeypatch):
    for method, chosen in (("ewgs", {"lr": 3e-3, "hessian_g": "3std"}),
                           ("dsq", {"lr": 1e-3, "dsq_alpha": 0.3, "dsq_alpha_mode": "fixed"})):
        tune.write_json({"method": method, "bits": "4/4", "epochs": 120, "seed": 0, "chosen": chosen},
                        str(tmp_path / "tune" / f"selection_{method}_w4a4.json"))
    real = fresh_seeds.RESULTS
    monkeypatch.setattr(fresh_seeds, "RESULTS", str(tmp_path))
    for f in ("selection_ste_w4a4.json", "selection_piecewise_w4a4.json", "selection_piecewise-slope1_w4a4.json"):
        with open(os.path.join(real, "tune", f)) as src:
            tune.write_json(json.load(src), str(tmp_path / "tune" / f))
    base_items, base_rows = fresh_seeds.plan("4/4")
    items, rows = fresh_seeds.plan("4/4", methods=("ewgs", "dsq"))
    assert [r["row"] for r in rows] == [r["row"] for r in base_rows][:4] + ["EWGS", "DSQ"] + \
        [r["row"] for r in base_rows][4:]
    assert [it for it in items if it["kind"] == "control"] == [it for it in base_items if it["kind"] == "control"]
    ewgs = [train_qat.parse_args(it["argv"]) for it in items if it["row"] == "EWGS"]
    assert [(a.seed, a.method, a.lr, a.hessian_g) for a in ewgs] == [(s, "ewgs", 3e-3, "3std") for s in (1, 2, 3, 4)]
    dsq = train_qat.parse_args(next(it["argv"] for it in items if it["row"] == "DSQ"))
    assert (dsq.dsq_alpha, dsq.dsq_alpha_mode, dsq.lr_alpha, dsq.group) == (0.3, "fixed", None, "main")


def test_staircase_against_ewgs_needs_p_below_0_0083():
    c = {"n": 4, "mean": 0.3, "higher_on": 4, "lower_on": 0, "p": 0.01}
    assert fresh_seeds.win_rule(c) is True
    assert fresh_seeds.win_rule({**c, "threshold": fresh_seeds.WIN_P_OTHERS}) is False
    assert fresh_seeds.win_rule({**c, "p": 0.005, "threshold": fresh_seeds.WIN_P_OTHERS}) is True
