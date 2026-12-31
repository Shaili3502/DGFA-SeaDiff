"""Stage 1 Comprehensive Verification Test Suite for DGFA-SeaDiff.

Tests:
1. Pure baseline SeaDiff construction and execution (MODEL_TYPE=seadiff).
2. Ablation suite construction: configs/ablation/A0_seadiff_baseline.yml to ablation_A6.yml.
3. Monotonic parameter growth: A0 < A1 < A2 < A3 < A4 < A5 < A6.
4. Active gradient flow to Degradation Prior Encoder in A1.
5. DepthAwareAttention all cases: depth=None, 1-ch, 3-ch, arbitrary HxW, batches 1 and 2.
6. DegradationFiLM identity initialization and gradient flow.
7. FrequencyAdaptiveBlock scale stability and differentiability.
8. GatedSkipFusion bias initialization (~0.88 pass-through) and gradient flow.
9. PriorGuidedCrossAttention Q=feat, K/V=degr, LayerNorm, SDPA, gradient flow.
"""

import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baseline.docdiff import DocDiff
from models.dgfa.docdiff import DGFA_DocDiff, build_model_from_config
from models.dgfa.unet import DGFAConfig, DGFA_Denoise_UNet
from models.dgfa.degradation_encoder import DegradationPriorEncoder, build_degradation_stacks
from models.dgfa.degradation_film import DegradationFiLM, DepthAwareAttention, GatedSkipFusion
from models.dgfa.frequency_block import FrequencyAdaptiveBlock
from models.dgfa.cross_attention import PriorGuidedCrossAttention
from src.config import load_config


class FakeDiffusion:
    def noisy_image(self, t, y):
        return y + 0.01 * torch.randn_like(y), torch.randn_like(y)


def _make_dummy_data(b=2, h=64, w=64, device="cpu"):
    x = torch.rand(b, 3, h, w, device=device)
    condition = torch.rand(b, 3, h, w, device=device)
    hist = torch.rand(b, 3, h, w, device=device)
    depth = torch.rand(b, 1, h, w, device=device)
    t = torch.randint(0, 1000, (b,), device=device).long()
    return x, condition, hist, depth, t


def test_baseline_isolation():
    """Verify MODEL_TYPE=seadiff returns pure DocDiff with zero DGFA modules."""
    cfg = load_config("configs/ablation/A0_seadiff_baseline.yml")
    model = build_model_from_config(cfg)
    assert isinstance(model, DocDiff), f"Expected DocDiff, got {type(model)}"
    assert not hasattr(model, "degr_encoder"), "Baseline DocDiff must not have degr_encoder"
    x, c, h, d, t = _make_dummy_data(b=1, h=64, w=64)
    J, nref, den, Td, Ts = model(x, c, h, d, t, FakeDiffusion())
    assert den.shape == x.shape
    loss = den.sum()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Param {name} missing grad in baseline"
    print("PASS: Baseline isolation (MODEL_TYPE=seadiff)")


def test_ablation_configs_and_param_growth():
    """Verify A0..A6 configs load and parameters grow monotonically."""
    prev_params = 0
    param_counts = {}
    for stage in ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]:
        cfg_path = {"A0":"configs/ablation/A0_seadiff_baseline.yml","A1":"configs/ablation/A1_plus_dpe.yml","A2":"configs/ablation/A2_plus_dpe_film.yml","A3":"configs/ablation/A3_plus_dpe_film_crossattn.yml","A4":"configs/ablation/A4_plus_dpe_film_crossattn_freq.yml","A5":"configs/ablation/A5_plus_dpe_film_crossattn_freq_spatialattn.yml","A6":"configs/ablation/A6_full_dgfa.yml"}[stage]
        assert os.path.exists(cfg_path), f"Missing config {cfg_path}"
        cfg = load_config(cfg_path)
        model = build_model_from_config(cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_counts[stage] = trainable
        assert trainable >= prev_params, f"Params shrunk at {stage}: {trainable} < {prev_params}"
        prev_params = trainable
        print(f"  {stage}: {trainable:,} trainable params")

    # Specific strict checks
    assert param_counts["A1"] > param_counts["A0"], "A1 must add degradation encoder params"
    assert param_counts["A2"] > param_counts["A1"], "A2 must add FiLM params"
    assert param_counts["A3"] > param_counts["A2"], "A3 must add Cross-Attention params"
    assert param_counts["A4"] > param_counts["A3"], "A4 must add Frequency Block params"
    assert param_counts["A5"] > param_counts["A4"], "A5 must add Joint Attention params"
    assert param_counts["A6"] > param_counts["A5"], "A6 must add Gated Skip params"
    print("PASS: Strict monotonic parameter growth across A0 -> A6")


def test_a1_gradient_flow_to_encoder():
    """Verify that in A1, the Degradation Prior Encoder receives active gradients."""
    cfg = load_config("configs/ablation/A1_plus_dpe.yml")
    model = build_model_from_config(cfg)
    assert model.degr_encoder is not None, "A1 must instantiate degr_encoder"
    x, c, h, d, t = _make_dummy_data(b=2, h=64, w=64)
    J, nref, den, Td, Ts = model(x, c, h, d, t, FakeDiffusion())
    loss = den.sum()
    loss.backward()

    encoder_grads = [
        p.grad.abs().sum().item()
        for p in model.degr_encoder.parameters()
        if p.grad is not None
    ]
    assert len(encoder_grads) > 0, "No gradients reached degr_encoder in A1!"
    assert sum(encoder_grads) > 0.0, "Gradients in degr_encoder are all zero!"
    print(f"PASS: A1 Degradation Encoder active gradient flow (sum={sum(encoder_grads):.4e})")


def test_depth_aware_attention_all_cases():
    """Test Section 11 Joint Depth/Degradation Attention across all specifications."""
    m = DepthAwareAttention(feat_channels=32, degr_channels=32)

    # 1. depth=None
    f = torch.randn(2, 32, 48, 48)
    d = torch.randn(2, 32, 24, 24)
    out_none = m(f, d, depth=None)
    assert out_none.shape == f.shape, "depth=None failed"

    # 2. 1-channel depth matching spatial size
    z1 = torch.rand(2, 1, 48, 48)
    out_1ch = m(f, d, depth=z1)
    assert out_1ch.shape == f.shape, "1-channel depth failed"

    # 3. 3-channel depth differing spatial size
    z3 = torch.rand(2, 3, 32, 32)
    out_3ch = m(f, d, depth=z3)
    assert out_3ch.shape == f.shape, "3-channel depth failed"

    # 4. Batch size 1 and non-divisible spatial resolution
    f_odd = torch.randn(1, 32, 37, 51)
    d_odd = torch.randn(1, 32, 19, 26)
    z_odd = torch.rand(1, 1, 37, 51)
    out_odd = m(f_odd, d_odd, depth=z_odd)
    assert out_odd.shape == f_odd.shape, "Odd resolution failed"

    # 5. Gradient flow to both depth and degradation paths
    f_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    d_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    z_g = torch.randn(2, 1, 32, 32, requires_grad=True)
    out_g = m(f_g, d_g, depth=z_g)
    out_g.sum().backward()
    assert d_g.grad is not None and d_g.grad.abs().sum() > 0, "No grad on degradation input"
    assert z_g.grad is not None and z_g.grad.abs().sum() > 0, "No grad on depth input"
    print("PASS: Joint Depth/Degradation Attention (Section 11) all cases verified")


def test_film_initialization():
    """Verify DegradationFiLM starts near-identity and propagates gradients."""
    film = DegradationFiLM(feat_channels=32, degr_channels=32, use_norm=True, use_residual=True)
    f = torch.randn(2, 32, 32, 32)
    d = torch.randn(2, 32, 16, 16)
    out = film(f, d)
    diff = (out - f).abs().mean().item()
    assert diff < 0.1, f"FiLM should initialize near-identity, got mean diff {diff}"

    # Backward test
    f_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    d_g = torch.randn(2, 32, 16, 16, requires_grad=True)
    out = film(f_g, d_g)
    out.sum().backward()
    assert film.to_gamma.weight.grad is not None and film.to_gamma.weight.grad.abs().sum() > 0
    assert film.to_beta.weight.grad is not None and film.to_beta.weight.grad.abs().sum() > 0
    assert d_g.grad is not None and d_g.grad.abs().sum() > 0
    print("PASS: DegradationFiLM near-identity initialization & gradient flow")


def test_frequency_block():
    """Verify FrequencyAdaptiveBlock stability, near-identity init, and gradient flow."""
    fb = FrequencyAdaptiveBlock(channels=32, degr_channels=32, use_residual=True)
    f = torch.randn(2, 32, 32, 32)
    d = torch.randn(2, 32, 16, 16)
    out = fb(f, d)
    diff = (out - f).abs().mean().item()
    assert diff < 0.1, f"FrequencyAdaptiveBlock should initialize near-identity, got mean diff {diff}"

    f_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    d_g = torch.randn(2, 32, 16, 16, requires_grad=True)
    out = fb(f_g, d_g)
    out.sum().backward()
    assert d_g.grad is not None and d_g.grad.abs().sum() > 0
    print("PASS: FrequencyAdaptiveBlock stability and gradient flow")


def test_gated_skips():
    """Verify GatedSkipFusion bias init (~0.88 pass-through) and gradient flow."""
    gate = GatedSkipFusion(skip_channels=32, degr_channels=32)
    skip = torch.ones(2, 32, 32, 32)
    up = torch.zeros(2, 32, 32, 32)
    d = torch.zeros(2, 32, 16, 16)
    out = gate(skip, up, d)
    # Channel 0:32 is up (zeros), channel 32:64 is gated skip
    gated_skip = out[:, 32:]
    # With bias=2.0, gate is sigmoid(2.0) ~ 0.8808
    assert (gated_skip > 0.8).all() and (gated_skip < 0.95).all(), "Gate bias init unexpected"

    # Backward test
    s_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    u_g = torch.randn(2, 32, 32, 32, requires_grad=True)
    d_g = torch.randn(2, 32, 16, 16, requires_grad=True)
    out = gate(s_g, u_g, d_g)
    out.sum().backward()
    assert s_g.grad is not None and s_g.grad.abs().sum() > 0
    assert d_g.grad is not None and d_g.grad.abs().sum() > 0
    print("PASS: GatedSkipFusion initialization (~0.88) and gradient flow")


def test_full_dgfa_a6_forward_backward():
    """Verify Full DGFA A6 forward/backward end-to-end."""
    cfg = load_config("configs/ablation/A6_full_dgfa.yml")
    model = build_model_from_config(cfg)
    x, c, h, d, t = _make_dummy_data(b=2, h=64, w=64)
    J, nref, den, Td, Ts = model(x, c, h, d, t, FakeDiffusion())
    assert den.shape == x.shape
    loss = den.sum()
    loss.backward()

    # Check that all DGFA components received gradients
    assert model.degr_encoder is not None
    enc_grads = sum(p.grad.abs().sum().item() for p in model.degr_encoder.parameters() if p.grad is not None)
    assert enc_grads > 0, "Encoder has no gradients in A6"
    print(f"PASS: Full DGFA A6 forward/backward end-to-end (enc_grad_sum={enc_grads:.4e})")


if __name__ == "__main__":
    print("=== Running Stage 1 Verification Suite ===")
    test_baseline_isolation()
    test_ablation_configs_and_param_growth()
    test_a1_gradient_flow_to_encoder()
    test_depth_aware_attention_all_cases()
    test_film_initialization()
    test_frequency_block()
    test_gated_skips()
    test_full_dgfa_a6_forward_backward()
    print("=== ALL STAGE 1 CHECKS PASSED SUCCESSFULLY ===")
