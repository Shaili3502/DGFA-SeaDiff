"""Regression tests for robust checkpointing + validation/eval infra (Phases 2-8).

Covers:
  1. last.pt atomic overwrite (no .tmp residue)
  2. best.pt persistence across later last.pt saves (lost-best bug regression)
  3. best.pt update on improvement (with best_iteration)
  4. numbered checkpoint preservation (never deleted by later saves)
  5. checkpoint loading round-trip (model/opt/best/best_iteration/experiment)
  6. resume info carries best_iteration (no guessing)
  7. validation history append (CSV header-once + JSON, never overwrite)
  8. dataset summary CSV/JSON generation (evaluate.py additive outputs)
  9. retrospective sweep helper (numbered discovery + CSV schema)
 10. SVG graph generation from CSVs (stdlib only)
 11. no test-set use in model selection (VAL disjoint from TEST roots)
 12. deterministic validation (same max_batches slice twice -> identical)

Fast and CPU-only. Does NOT start training.
"""

import csv
import json
import os

import pytest
import torch

from src.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    atomic_torch_save,
    load_checkpoint,
    save_checkpoint,
)
from src.config import load_config
from data.data import resolve_dataset_subdirs

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiny_net():
    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(),
                               torch.nn.Linear(4, 2))


def _tiny_opt(net):
    return torch.optim.AdamW(net.parameters(), lr=1e-4)


# 1. last.pt atomic overwrite --------------------------------------------------

def test_last_pt_atomic_overwrite_no_tmp(tmp_path):
    p = str(tmp_path / "checkpoints" / "last.pt")
    net, opt = _tiny_net(), None
    net2 = _tiny_net()
    opt = _tiny_opt(net)
    save_checkpoint(p, network=net, optimizer=opt, iteration=5000,
                    best_metric=20.0, best_iteration=5000,
                    config={"MODEL_TYPE": "dgfa"})
    save_checkpoint(p, network=net, optimizer=opt, iteration=10000,
                    best_metric=21.0, best_iteration=10000,
                    config={"MODEL_TYPE": "dgfa"})
    leftovers = [f for f in os.listdir(os.path.dirname(p)) if ".tmp" in f]
    assert leftovers == [], f"tmp residue: {leftovers}"
    info = load_checkpoint(p, network=net2, device="cpu")
    assert info["iteration"] == 10000
    assert info["best_metric"] == pytest.approx(21.0)
    assert info["best_iteration"] == 10000


# 2. best.pt persistence (THE lost-best regression test) ------------------------

def test_best_pt_survives_later_last_saves(tmp_path):
    d = str(tmp_path / "checkpoints")
    net, opt = _tiny_net(), _tiny_opt(_tiny_net())
    opt = _tiny_opt(net)
    best = os.path.join(d, "best.pt")
    last = os.path.join(d, "last.pt")
    save_checkpoint(best, network=net, optimizer=opt, iteration=20000,
                    best_metric=25.0, best_iteration=20000,
                    config={"MODEL_TYPE": "dgfa"})
    # Many subsequent last.pt saves must NEVER delete best.pt (v2 bug).
    for it in (25000, 30000, 35000, 40000):
        save_checkpoint(last, network=net, optimizer=opt, iteration=it,
                        best_metric=25.0, best_iteration=20000,
                        config={"MODEL_TYPE": "dgfa"})
    assert os.path.isfile(best), "best.pt was deleted by a later last.pt save"
    info = load_checkpoint(best, device="cpu")
    assert info["iteration"] == 20000
    assert info["best_iteration"] == 20000


# 3. best.pt update on improvement ----------------------------------------------

def test_best_pt_update_records_iteration(tmp_path):
    d = str(tmp_path / "checkpoints")
    net, opt = _tiny_net(), None
    net_o = _tiny_net()
    opt = _tiny_opt(net_o)
    best = os.path.join(d, "best.pt")
    save_checkpoint(best, network=net_o, optimizer=opt, iteration=20000,
                    best_metric=25.0, best_iteration=20000,
                    config={"MODEL_TYPE": "dgfa"})
    save_checkpoint(best, network=net_o, optimizer=opt, iteration=30000,
                    best_metric=25.5, best_iteration=30000,
                    config={"MODEL_TYPE": "dgfa"})
    info = load_checkpoint(best, device="cpu")
    assert info["best_metric"] == pytest.approx(25.5)
    assert info["best_iteration"] == 30000
    assert info["iteration"] == 30000


# 4. numbered checkpoint preservation --------------------------------------------

def test_numbered_checkpoints_preserved(tmp_path):
    d = str(tmp_path / "checkpoints")
    net = _tiny_net()
    opt = _tiny_opt(net)
    paths = []
    for it in (5000, 10000, 15000):
        p = os.path.join(d, f"checkpoint_iter_{it:06d}.pt")
        save_checkpoint(p, network=net, optimizer=opt, iteration=it,
                        best_metric=20.0, best_iteration=5000,
                        config={"MODEL_TYPE": "dgfa"})
        paths.append(p)
    save_checkpoint(os.path.join(d, "last.pt"), network=net, optimizer=opt,
                    iteration=15000, best_metric=20.0, best_iteration=5000,
                    config={"MODEL_TYPE": "dgfa"})
    save_checkpoint(os.path.join(d, "best.pt"), network=net, optimizer=opt,
                    iteration=5000, best_metric=20.0, best_iteration=5000,
                    config={"MODEL_TYPE": "dgfa"})
    for p in paths:
        assert os.path.isfile(p), f"numbered checkpoint deleted: {p}"
        assert load_checkpoint(p, device="cpu")["iteration"] == int(
            os.path.basename(p)[16:22])


# 5. loading round-trip ------------------------------------------------------------

def test_checkpoint_round_trip_full_state(tmp_path):
    assert CHECKPOINT_FORMAT_VERSION >= 3
    net = _tiny_net()
    opt = _tiny_opt(net)
    x = torch.randn(2, 4)
    opt.zero_grad()
    net(x).sum().backward()
    opt.step()
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, network=net, optimizer=opt, iteration=5000,
                    best_metric=21.5, best_iteration=5000, metric_name="psnr",
                    config={"MODEL_TYPE": "dgfa"},
                    ema_state_dict={"dummy": 1},
                    experiment={"experiment": "test"})
    net2 = _tiny_net()
    opt2 = _tiny_opt(net2)
    info = load_checkpoint(p, network=net2, optimizer=opt2, device="cpu")
    assert info["iteration"] == 5000
    assert info["best_metric"] == pytest.approx(21.5)
    assert info["best_iteration"] == 5000
    assert info["metric_name"] == "psnr"
    assert info["ema_state_dict"] == {"dummy": 1}
    assert info["experiment"] == {"experiment": "test"}
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.equal(a, b)


# 6. resume carries best_iteration --------------------------------------------------

def test_resume_info_carries_best_iteration(tmp_path):
    net = _tiny_net()
    opt = _tiny_opt(net)
    p = str(tmp_path / "last.pt")
    save_checkpoint(p, network=net, optimizer=opt, iteration=380000,
                    best_metric=25.27, best_iteration=340000,
                    config={"MODEL_TYPE": "dgfa"})
    info = load_checkpoint(p, device="cpu")
    # Trainer resumes with these exact values (never guessed).
    assert info["iteration"] == 380000
    assert info["best_metric"] == pytest.approx(25.27)
    assert info["best_iteration"] == 340000


# 7. validation history append -------------------------------------------------------

def test_validation_history_append_never_overwrites(tmp_path):
    import types
    from src.trainer import Trainer
    fake = types.SimpleNamespace(
        metrics_dir=str(tmp_path / "metrics"),
        val_history_csv=str(tmp_path / "metrics" / "validation_history.csv"),
        val_history_json=str(tmp_path / "metrics" / "validation_history.json"),
        val_history=[],
    )
    rows = [
        {"iteration": 5000, "validation_psnr": 20.0, "validation_ssim": 0.8,
         "learning_rate": 1e-4, "training_loss": 0.5, "best_so_far": 20.0,
         "best_iteration": 5000, "improvement": 0.0, "timestamp": "t0"},
        {"iteration": 10000, "validation_psnr": 21.0, "validation_ssim": 0.82,
         "learning_rate": 1e-4, "training_loss": 0.4, "best_so_far": 21.0,
         "best_iteration": 10000, "improvement": 1.0, "timestamp": "t1"},
    ]
    for r in rows:
        Trainer._append_validation_history(fake, r)
    with open(fake.val_history_csv, newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == 2
    assert [int(r["iteration"]) for r in saved] == [5000, 10000]
    assert json.load(open(fake.val_history_json))[1]["best_iteration"] == 10000


# 8. dataset summary outputs ------------------------------------------------------------

def test_evaluate_writes_summary_csv_and_json(tmp_path):
    from tools.evaluate import run_evaluation
    res = run_evaluation(
        config_path=os.path.join(PROJECT, "configs", "ablation", "A0_seadiff_baseline.yml"),
        checkpoint_path=None, dataset=None, metrics=["psnr", "ssim"],
        device="cpu", output_dir=str(tmp_path / "eval"))
    assert os.path.isfile(res["summary_csv_path"])
    assert os.path.isfile(res["dataset_json_path"])
    with open(res["summary_csv_path"], newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["num_samples"] == str(res["num_images"])
    assert float(rows[0]["mean_psnr"]) == pytest.approx(
        res["summary"]["PSNR"]["mean"])
    ds = json.load(open(res["dataset_json_path"]))
    assert ds["num_samples"] == res["num_images"]


# 9. retrospective sweep helpers ----------------------------------------------------------

def test_numbered_discovery_and_schema(tmp_path):
    from tools.evaluate_checkpoints import (
        numbered_checkpoints, CHECKPOINT_METRICS_COLUMNS)
    d = tmp_path / "checkpoints"
    d.mkdir()
    net = _tiny_net()
    opt = _tiny_opt(net)
    for it in (5000, 10000):
        save_checkpoint(str(d / f"checkpoint_iter_{it:06d}.pt"),
                        network=net, optimizer=opt, iteration=it,
                        config={"MODEL_TYPE": "dgfa"})
    (d / "last.pt").write_bytes(b"x")
    found = numbered_checkpoints(str(d))
    assert [i for i, _ in found] == [5000, 10000]
    assert CHECKPOINT_METRICS_COLUMNS == [
        "iteration", "checkpoint_path", "dataset", "mean_psnr", "std_psnr",
        "mean_ssim", "std_ssim", "num_samples"]


# 10. SVG graph generation ---------------------------------------------------------------------

def test_plot_results_from_csvs(tmp_path):
    from tools.plot_results import line_svg
    out = str(tmp_path / "plots" / "t.svg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    line_svg(out, "T", "x", "y",
             [("A", "#1f77b4", [(1, 2.0), (2, 3.0)]),
              ("B", "#ff7f0e", [(1, 1.0), (2, 1.5)])])
    content = open(out).read()
    assert "<svg" in content and "polyline" in content


# 11. no test-set use in selection ---------------------------------------------------------------

def _names(root):
    return set(os.listdir(os.path.join(root, "input")))


def test_val_disjoint_from_test_sets():
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_balanced_reference.yml"))
    val_roots = cfg.DATASETS["VAL"]
    test_roots = ["staged/UIEB_test100", "staged/EUVP_test515"]
    for v in val_roots:
        v_names = _names(os.path.join(PROJECT, v))
        for t in test_roots:
            t_names = _names(os.path.join(PROJECT, t))
            stripped = {n.split("_", 1)[-1]
                        if n.startswith(("dark_", "imgnet_", "scenes_")) else n
                        for n in t_names}
            assert not (v_names & t_names), f"VAL {v} overlaps TEST {t}"
            assert not (v_names & stripped), f"VAL {v} overlaps TEST {t} (stripped)"


def test_train_disjoint_from_val_and_test():
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_balanced_reference.yml"))
    train_names, val_names = set(), set()
    for r in cfg.DATASETS["TRAIN"]:
        train_names |= _names(os.path.join(PROJECT, r))
    for r in cfg.DATASETS["VAL"]:
        val_names |= _names(os.path.join(PROJECT, r))
    assert not (train_names & val_names), "TRAIN overlaps VAL"
    assert not (train_names & _names(os.path.join(PROJECT, "staged/UIEB_test100")))


def test_balanced_config_cadence():
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_balanced_reference.yml"))
    assert cfg.SAVE_MODEL_EVERY == 5000
    assert cfg.VALIDATE_EVERY == 5000
    assert str(cfg.VAL_METRIC).lower() == "psnr"
    assert cfg.OUTPUT_DIR == "results/run_A6_balanced"


# 12. deterministic validation ----------------------------------------------------------------------

def test_deterministic_validation_slice():
    from src.trainer import Trainer
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_balanced_reference.yml"))
    cfg._dict["DEVICE"] = "cpu"
    cfg._dict["NUM_WORKERS"] = 0
    trainer = Trainer(cfg)
    try:
        a = trainer.validate_metric(max_batches=1)
        b = trainer.validate_metric(max_batches=1)
    finally:
        del trainer
    assert a[2] == b[2] and a[2] > 0
    assert a[0] == pytest.approx(b[0])
    # SSIM conv path can differ at ~1e-8 across calls (oneDNN reduction
    # order); determinism requirement is reproducibility within 1e-6.
    assert a[1] == pytest.approx(b[1], abs=1e-6)


# 13. per-dataset clean validation (§6 mandatory schema) --------------------------------------------

def test_subset_key_mapping():
    from src.trainer import subset_key_for_root
    assert subset_key_for_root("staged/UIEB_val90") == "uieb"
    assert subset_key_for_root("staged/EUVP_dark_val_A7") == "euvp_dark"
    assert subset_key_for_root("staged/EUVP_imagenet_val_A7") == "euvp_imagenet"
    assert subset_key_for_root("staged/EUVP_scenes_val100") == "euvp_scenes"
    assert subset_key_for_root("staged/SOMETHING_else", 3) == "sub3"


def test_per_subset_validation_split():
    from src.trainer import Trainer, VALIDATION_HISTORY_COLUMNS
    for col in ("uieb_val_psnr", "uieb_val_ssim", "uieb_val_n",
                "euvp_val_psnr", "euvp_val_ssim", "euvp_val_n",
                "euvp_dark_val_psnr", "euvp_imagenet_val_psnr",
                "euvp_scenes_val_psnr"):
        assert col in VALIDATION_HISTORY_COLUMNS
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_scenes_only_60k.yml"))
    cfg._dict["DEVICE"] = "cpu"
    cfg._dict["NUM_WORKERS"] = 0
    trainer = Trainer(cfg)
    try:
        keys = [k for k, _, _ in trainer.dataloader_eval_subsets]
        assert keys == ["uieb", "euvp_scenes"]
        per = trainer.validate_metric_per_subset(max_batches=1)
        assert set(per.keys()) == {"uieb", "euvp_scenes"}
        assert per["uieb"][2] == 1 and per["euvp_scenes"][2] == 1
        for v in per.values():
            assert v[0] == v[0] and v[1] == v[1]  # no NaN on real data
    finally:
        del trainer


# 14. resume adopts superior sibling best.pt threshold ------------------------------

def test_resume_adopts_sibling_best_threshold(tmp_path):
    """last.pt is written pre-validation so its best_* can lag one validation
    behind best.pt. Resume must adopt the strictly-better sibling threshold
    (weights still come from the resume checkpoint)."""
    import shutil
    from models.dgfa.docdiff import build_model_from_config
    from src.trainer import Trainer
    d = tmp_path / "exp" / "checkpoints"
    d.mkdir(parents=True)
    cfg0 = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_scenes_only_60k.yml"))
    net0 = build_model_from_config(cfg0)
    opt0 = torch.optim.AdamW(net0.parameters())
    save_checkpoint(str(d / "last.pt"), network=net0, optimizer=opt0,
                    iteration=20000, best_metric=27.0, best_iteration=15000,
                    config=cfg0)
    save_checkpoint(str(d / "best.pt"), network=net0, optimizer=opt0,
                    iteration=20000, best_metric=28.1, best_iteration=20000,
                    config=cfg0)
    del net0, opt0
    cfg = load_config(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_scenes_only_60k.yml"))
    cfg._dict["DEVICE"] = "cpu"
    cfg._dict["NUM_WORKERS"] = 0
    cfg._dict["OUTPUT_DIR"] = str(tmp_path / "exp")
    trainer = Trainer(cfg, resume=str(d / "last.pt"))
    try:
        assert trainer.continue_training_steps == 20000
        assert trainer.best_metric == pytest.approx(28.1)
        assert trainer.best_iteration == 20000
    finally:
        del trainer
