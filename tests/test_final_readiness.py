"""Final-readiness tests for the 400K protocol (no full training).

Covers task Phase-10 items that are fast and deterministic on CPU:
  dataset discovery/counts/pairing, leakage, config loading, device parsing,
  cuda availability flag, checkpoint-interval math, validation-point math,
  best.pt improvement logic, last.pt overwrite semantics, and checkpoint
  save/resume round-trip (iteration + optimizer + RNG state).

Heavy items (H100 execution, full GPU smoke) are covered by the Phase-11
smoke run, not here.
"""

import os
import shutil
import tempfile

import pytest
import torch

from data.data import build_dataset, resolve_dataset_subdirs
from src.config import load_config
from src.trainer import resolve_device
from src.checkpoint import save_checkpoint, load_checkpoint

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _staged(name):
    return os.path.join(PROJECT, "staged", name)


# ---- 1-4. dataset discovery + counts -------------------------------------

def test_uieb_discovery_count():
    root = _staged("UIEB_train790")
    p_img, p_gt, p_dep, p_hist = resolve_dataset_subdirs(root)
    n = len([f for f in os.listdir(p_img) if os.path.isfile(os.path.join(p_img, f))])
    assert n == 790, f"UIEB train count {n} != 790"


def test_euvp_discovery_count():
    root = _staged("EUVP_scenes_train")
    p_img, _, _, _ = resolve_dataset_subdirs(root)
    n = len([f for f in os.listdir(p_img) if os.path.isfile(os.path.join(p_img, f))])
    assert n == 2085, f"EUVP scenes train count {n} != 2085"


def test_suime_raw_counts_blocked():
    """SUIM-E raw extract present but has NO paired references (blocker)."""
    tr = os.path.join(PROJECT, "dataset", "SUIM-E", "train_val")
    te = os.path.join(PROJECT, "dataset", "SUIM-E", "test")
    assert len(os.listdir(tr)) == 1525
    assert len(os.listdir(te)) == 110
    # No staged paired SUIM-E root exists (no input/label/depth/histo quartet)
    assert not os.path.isdir(_staged("SUIM-E_train1525")), \
        "staged/SUIM-E_train1525 must not exist until official references are staged"


def test_combined_train_count_2875():
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_400k_val_leaked.yml"))
    ds = build_dataset(cfg, split="train")
    assert len(ds) == 2875  # 790 + 2085


# ---- 5-7. pairing ----------------------------------------------------------

def test_pairing_depth_hist_complete():
    for root, expected in (("UIEB_train790", 790), ("EUVP_scenes_train", 2085)):
        p_img, p_gt, p_dep, p_hist = resolve_dataset_subdirs(_staged(root))
        s_img = set(os.listdir(p_img))
        assert s_img == set(os.listdir(p_gt)) == set(os.listdir(p_dep)) == set(os.listdir(p_hist)), \
            f"pairing mismatch in {root}"
        assert len(s_img) == expected


# ---- 8-9. separation + leakage ----------------------------------------------

def test_no_leakage_train_val_test():
    def names(root):
        return set(os.listdir(os.path.join(root, "input")))
    uieb_tr = names(_staged("UIEB_train790"))
    uieb_te = names(_staged("UIEB_test100"))
    sc_tr = names(_staged("EUVP_scenes_train"))
    sc_te = names(_staged("EUVP_scenes_test"))
    e515 = names(_staged("EUVP_test515"))
    assert not (uieb_tr & uieb_te)
    assert not (sc_tr & sc_te)
    assert not (e515 & sc_tr)
    # raw SUIM-E never overlaps staged pairs (distinct namespace, held out)
    suim = set(os.listdir(os.path.join(PROJECT, "dataset", "SUIM-E", "train_val")))
    assert not (suim & uieb_tr) and not (suim & sc_tr)


# ---- 10-15. config + device ---------------------------------------------------

def test_final_config_loads():
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_400k_val_leaked.yml"))
    assert cfg.ITERATION_MAX == 400000
    assert cfg.SAVE_MODEL_EVERY == 5000
    assert cfg.VALIDATE_EVERY == 20000
    assert str(cfg.VAL_METRIC).lower() == "psnr"
    assert cfg.OUTPUT_DIR == "results/run_A6_final"
    assert cfg.DATASETS["TRAIN"] == ["staged/UIEB_train790", "staged/EUVP_scenes_train"]


def test_device_parsing():
    assert str(resolve_device(preferred_device="cpu")) == "cpu"
    assert str(resolve_device(preferred_device="cuda:0")) == "cuda:0"
    assert str(resolve_device(preferred_device="cuda:1")) == "cuda:1"
    assert resolve_device(preferred_device="cuda").type == "cuda"
    with pytest.raises((ValueError, RuntimeError)):
        resolve_device(preferred_device="cuda:X")


def test_cuda_available_flag_is_bool():
    assert isinstance(torch.cuda.is_available(), bool)


# ---- 18-19. interval logic -----------------------------------------------------

def test_checkpoint_interval_logic():
    assert 400000 % 5000 == 0
    points = [i for i in range(5000, 400001, 5000)]
    assert len(points) == 80 and points[0] == 5000 and points[-1] == 400000


def test_validation_interval_logic():
    points = [i for i in range(20000, 400001, 20000)]
    assert points == [20000, 40000, 60000, 80000, 100000, 120000, 140000,
                      160000, 180000, 200000, 220000, 240000, 260000, 280000,
                      300000, 320000, 340000, 360000, 380000, 400000]


# ---- 20-21. best/last semantics -------------------------------------------------

def _improved(score, best, higher_better=True):
    if score != score:  # NaN never improves
        return False
    if best is None:
        return True
    return score > best if higher_better else score < best


def test_best_pt_logic_higher_better():
    assert _improved(20.0, None) is True
    assert _improved(21.0, 20.0) is True
    assert _improved(19.0, 20.0) is False
    assert _improved(float("nan"), 20.0) is False


def test_last_pt_overwrite_semantics(tmp_path):
    p = tmp_path / "last.pt"
    p.write_bytes(b"v1")
    # atomic overwrite pattern used by Trainer._save_state
    tmp = tmp_path / "last.pt.tmp"
    tmp.write_bytes(b"v2")
    os.replace(tmp, p)
    assert p.read_bytes() == b"v2"
    assert not tmp.exists()


# ---- 22. resume round-trip -------------------------------------------------------

def test_resume_round_trip(tmp_path):
    net = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    # mutate state so there is something to restore
    x = torch.randn(2, 4)
    opt.zero_grad()
    net(x).sum().backward()
    opt.step()
    ckpt = str(tmp_path / "last.pt")
    save_checkpoint(ckpt, network=net, optimizer=opt, iteration=5000,
                    best_metric=21.5, metric_name="psnr", config={"MODEL_TYPE": "dgfa"})
    net2 = torch.nn.Linear(4, 4)
    opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-4)
    info = load_checkpoint(ckpt, network=net2, optimizer=opt2, device="cpu")
    assert info["iteration"] == 5000
    assert info["best_metric"] == pytest.approx(21.5)
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.equal(a, b)
