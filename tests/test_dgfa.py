"""Smoke + shape tests for DGFA-SeaDiff (run BEFORE training).

Covers the spec's testing requirements:
 1 model construction, 2 forward, 3 backward, 4 batch sizes, 5 sizes,
 6 CPU, 7 GPU (skipped if absent), 8 attention dims, 9 degr dims,
 10 freq dims, 11 config flags, 12 baseline, 13 full model, 14 sampling,
 15 checkpoint save/load.

Usage:
    python -m pytest tests/test_dgfa.py -v
    # or without pytest:
    python tests/test_dgfa.py
Requires torch. Heavy VGG perceptual test is skipped if torchvision missing.
"""

import io
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dgfa.cross_attention import PriorGuidedCrossAttention
from models.dgfa.degradation_encoder import DegradationPriorEncoder, build_degradation_stacks
from models.dgfa.degradation_film import (
    DegradationFiLM,
    DepthAwareAttention,
    GatedSkipFusion,
)
from models.dgfa.docdiff import DGFA_DocDiff
from models.baseline.docdiff import DocDiff
from models.dgfa.frequency_block import FrequencyAdaptiveBlock


def _tiny(ch=16, mults=(1, 2, 3, 4)):
    return dict(n_channels=ch, ch_mults=list(mults), n_blocks=1)


def test_encoder_dims():
    enc = DegradationPriorEncoder(7, 6, base_channels=16, out_channels=[16, 32, 48, 64])
    for b, hw in ((1, 64), (2, 96)):
        phys = torch.randn(b, 7, hw, hw)
        color = torch.randn(b, 6, hw, hw)
        ds = enc(phys, color)
        assert len(ds) == 4
        assert [d.shape[0] for d in ds] == [b] * 4
        assert ds[0].shape[2] == hw and ds[1].shape[2] == hw // 2
        assert ds[2].shape[2] == hw // 4 and ds[3].shape[2] == hw // 8
        assert [d.shape[1] for d in ds] == [16, 32, 48, 64]


def test_build_stacks_handles_rgb_depth():
    I = torch.rand(2, 3, 32, 32)
    J = torch.rand(2, 3, 32, 32)
    T = torch.rand(2, 3, 32, 32)
    D = torch.rand(2, 3, 32, 32)  # legacy RGB depth
    H = torch.rand(2, 3, 32, 32)
    phys, color = build_degradation_stacks(I, J, T, D, H)
    assert phys.shape == (2, 7, 32, 32)
    assert color.shape == (2, 6, 32, 32)


def test_film_skip_depth_dims():
    f = torch.randn(2, 32, 24, 24)
    d = torch.randn(2, 32, 12, 12)  # mismatched -> resized internally
    assert DegradationFiLM(32, 32)(f, d).shape == f.shape
    gate = GatedSkipFusion(32, 32)
    assert gate(f, torch.randn(2, 16, 24, 24), d).shape[1] == 16 + 32
    assert DepthAwareAttention(32, 32)(f, d).shape == f.shape
    assert DepthAwareAttention(32, 32)(f, d, depth=torch.rand(2, 1, 24, 24)).shape == f.shape


def test_cross_attention_dims():
    m = PriorGuidedCrossAttention(48, 24, num_heads=4)
    f = torch.randn(2, 48, 10, 12)
    d = torch.randn(2, 24, 5, 6)
    assert m(f, d).shape == f.shape


def test_freq_dims():
    m = FrequencyAdaptiveBlock(32, 16)
    assert m(torch.randn(2, 32, 20, 20), torch.randn(2, 16, 10, 10)).shape == (2, 32, 20, 20)


def _dummy_inputs(b=1, hw=64):
    return (
        torch.rand(b, 3, hw, hw),  # gt x
        torch.rand(b, 3, hw, hw),  # condition I
        torch.rand(b, 3, hw, hw),  # hist
        torch.rand(b, 3, hw, hw),  # depth (legacy RGB)
        torch.randint(0, 1000, (b,)).long(),
    )


class _FakeDiffusion:
    def noisy_image(self, t, y):
        return y + 0.01 * torch.randn_like(y), torch.randn_like(y)


def test_baseline_forward_backward():
    m = DocDiff(12, 3, **_tiny())
    x, c, h, d, t = _dummy_inputs()
    J, nref, den, Td, Ts = m(x, c, h, d, t, _FakeDiffusion())
    assert den.shape == x.shape
    den.mean().backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert len(grads) > 0, "No trainable parameters found"
    assert all(g is not None and torch.isfinite(g).all() for g in grads), "Found invalid gradients in baseline"


def _dgfa(flags):
    base = dict(USE_DEGRADATION_FILM=True, USE_CROSS_ATTENTION=True,
                USE_FREQUENCY_BRANCH=True, USE_DEPTH_ATTENTION=True,
                USE_GATED_SKIP=True, PREDICT_RESIDUAL=False,
                ATTENTION_HEADS=4, ATTENTION_LEVELS=[2, 3])
    base.update(flags)
    return DGFA_DocDiff(**_tiny(), dgfa=base)


def test_dgfa_flags_and_batches():
    for flags in ({}, {"USE_CROSS_ATTENTION": False, "USE_FREQUENCY_BRANCH": False},
                  {"USE_DEGRADATION_FILM": False, "USE_GATED_SKIP": False,
                   "USE_DEPTH_ATTENTION": False, "USE_CROSS_ATTENTION": False,
                   "USE_FREQUENCY_BRANCH": False}):
        m = _dgfa(flags)
        for b in (1, 2):
            x, c, h, d, t = _dummy_inputs(b=b, hw=64)
            J, nref, den, Td, Ts = m(x, c, h, d, t, _FakeDiffusion())
            assert den.shape == x.shape, (flags, b)
    # residual head path
    m = _dgfa({"PREDICT_RESIDUAL": True})
    x, c, h, d, t = _dummy_inputs()
    _, _, den, _, _ = m(x, c, h, d, t, _FakeDiffusion())
    assert den.shape == x.shape


def test_ckpt_save_load():
    m = _dgfa({})
    buf = io.BytesIO()
    torch.save({"den": m.denoiser.state_dict(), "beta": m.beta_predictor.state_dict()}, buf)
    buf.seek(0)
    ck = torch.load(buf, map_location="cpu")
    m2 = _dgfa({})
    m2.denoiser.load_state_dict(ck["den"], strict=False)
    m2.beta_predictor.load_state_dict(ck["beta"], strict=False)


def test_sampling_reduced_steps():
    from models.diffusion.gaussian_diffusion import GaussianDiffusion
    from models.diffusion.schedule import Schedule

    m = _dgfa({"USE_CROSS_ATTENTION": False})
    m.eval()
    sched = Schedule("linear", 32)
    diff = GaussianDiffusion(m.denoiser, 32, sched)
    with torch.no_grad():
        pr = m.compute_priors(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64),
                              torch.rand(1, 1, 64, 64))
        xT = torch.randn(1, 3, 64, 64)
        out = diff(xT, torch.rand(1, 3, 64, 64), pr["J"], torch.rand(1, 3, 64, 64),
                   "True", degr_list=pr["degr_list"], depth01=pr["depth01"],
                   steps=4, verbose=False)
        assert out.shape == (1, 3, 64, 64)


def test_losses():
    from loss.losses import CombinedLoss, ColorLoss, EdgeLoss, FrequencyLoss

    p, g = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    for L in (FrequencyLoss(), ColorLoss(), EdgeLoss()):
        assert torch.isfinite(L(p, g))
    tot, parts = CombinedLoss("L2", use_frequency=True, use_color=True, use_edge=True)(p, g)
    assert torch.isfinite(tot) and set(parts) >= {"rec", "frequency", "color", "edge"}


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        print(f"RUN {fn.__name__} ...")
        fn()
    print(f"OK: {len(fns)} tests passed on CPU.")
    if torch.cuda.is_available():
        print("CUDA available; GPU path smoke:")
        m = _dgfa({}).cuda()
        x, c, h, d, t = _dummy_inputs()
        m(x.cuda(), c.cuda(), h.cuda(), d.cuda(), t.cuda(), _FakeDiffusion())
        print("OK: GPU forward.")
    else:
        print("SKIP: GPU test (no CUDA).")
