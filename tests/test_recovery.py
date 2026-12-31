"""Safe regression tests for power-cut recovery infra (no training, no tmux shaili).

Covers: selector RESUME/FRESH/COMPLETE/corrupt-fallback, recovery script
dry-run safety (never creates sessions), service file sanity. All checkpoint
fixtures live in tmp_path. The real tmux session "shaili" is never touched.
"""

import os
import re
import subprocess

import pytest
import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELECTOR = os.path.join(PROJECT, "tools", "select_resume_checkpoint.py")
RECOVERY = os.path.join(PROJECT, "tools", "dgfa_recovery.sh")
SERVICE = os.path.join(PROJECT, "systemd", "dgfa-seadiff-recovery.service")
VENV_PY = os.path.join(PROJECT, "venv", "bin", "python")


def _ckpt(path, iteration):
    torch.save({"iteration": iteration,
                "model_state_dict": torch.nn.Linear(2, 2).state_dict()}, path)


def _run_selector(ckpt_dir, itermax):
    p = subprocess.run([VENV_PY, SELECTOR, "--checkpoint-dir", ckpt_dir,
                        "--iteration-max", str(itermax)],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip().splitlines()[-1]


def test_selector_prefers_valid_last(tmp_path):
    _ckpt(str(tmp_path / "checkpoint_iter_000020.pt"), 20)
    _ckpt(str(tmp_path / "last.pt"), 25)
    assert _run_selector(str(tmp_path), 400000).startswith("RESUME:") and \
        _run_selector(str(tmp_path), 400000).endswith(":25")


def test_selector_falls_back_to_numbered(tmp_path):
    _ckpt(str(tmp_path / "checkpoint_iter_000010.pt"), 10)
    _ckpt(str(tmp_path / "checkpoint_iter_000020.pt"), 20)
    (tmp_path / "last.pt").write_bytes(b"\x00\x01truncated")
    assert _run_selector(str(tmp_path), 400000).endswith(":20")


def test_selector_fresh_when_nothing_valid(tmp_path):
    (tmp_path / "last.pt").write_bytes(b"garbage")
    assert _run_selector(str(tmp_path), 400000) == "FRESH"


def test_selector_complete_when_done(tmp_path):
    _ckpt(str(tmp_path / "last.pt"), 400000)
    assert _run_selector(str(tmp_path), 400000) == "COMPLETE:400000"


def test_recovery_dry_run_never_creates_session(tmp_path):
    before = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout
    assert "shaili" in before  # the live session exists; we must not disturb it
    env = dict(os.environ, DGFA_TMUX_SESSION="dgfa_recovery_pytest_tmp")
    p = subprocess.run(["bash", RECOVERY], capture_output=True, text=True,
                       timeout=300, cwd=PROJECT, env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    after = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout
    assert "dgfa_recovery_pytest_tmp" not in after
    assert "shaili" in after


def test_service_file_sanity():
    text = open(SERVICE).read()
    assert "Type=oneshot" in text
    assert "RestartSec=300" in text
    assert "dgfa_recovery.sh --live" in text
    assert "WantedBy=default.target" in text
    assert "pkill" not in text and "killall" not in text
    # ITERATION_MAX cross-check helper pattern used by recovery script
    assert "ITERATION_MAX" in open(
        os.path.join(PROJECT, "tools", "dgfa_recovery.sh")).read()
    m = re.search(r"^\s*ITERATION_MAX\s*:\s*(\d+)",
                  open(os.path.join(PROJECT, "configs", "legacy_runs", "DGFA_S_scenes_only_60k.yml")).read(), re.M)
    assert m and int(m.group(1)) == 400000


def _balanced_sampler(seed, n_uieb=700, n_euvp=1985):
    # Mirrors src/trainer.py balanced-sampler construction exactly.
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    weights = [1.0 / n_uieb] * n_uieb + [1.0 / n_euvp] * n_euvp
    return torch.utils.data.WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=n_uieb + n_euvp, replacement=True, generator=g)


def test_balanced_sampler_restart_unbiased():
    # Resume rebuilds the sampler from a freshly seeded generator (sampler
    # iterator state is not persisted). With replacement + fixed weights the
    # draws are i.i.d., so a restarted sequence must still be ~50/50 per root.
    for seg in (_balanced_sampler(0), _balanced_sampler(0)):  # run + resume
        draws = list(seg)[:2685]
        uieb_share = sum(1 for d in draws if d < 700) / len(draws)
        assert uieb_share == pytest.approx(0.5, abs=0.03)


def test_recovery_waits_for_gpu_not_fail_fast():
    # Bounded boot-wait (slow poll, never a spin) must exist for nvidia-smi
    # and CUDA checks.
    text = open(os.path.join(PROJECT, "tools", "dgfa_recovery.sh")).read()
    assert "DGFA_GPU_WAIT_SECS" in text and "DGFA_GPU_RETRIES" in text
    assert text.count("sleep \"$GPU_WAIT_SECS\"") >= 2


def test_training_lock_single_holder(tmp_path):
    import sys
    sys.path.insert(0, PROJECT)
    from src import runlock
    d = str(tmp_path / "exp")
    fh = runlock.acquire_training_lock(d)
    assert fh is not None
    assert runlock.probe_training_lock(d) is True
    # Contender (even same process, separate open) is refused.
    assert runlock.acquire_training_lock(d) is None
    runlock.release_training_lock(fh)
    assert runlock.probe_training_lock(d) is False
    fh2 = runlock.acquire_training_lock(d)
    assert fh2 is not None
    runlock.release_training_lock(fh2)


def test_train_entry_refuses_duplicate():
    text = open(os.path.join(PROJECT, "train.py")).read()
    assert "acquire_training_lock" in text
    assert "sys.exit(2)" in text


def test_recovery_checks_training_lock():
    text = open(os.path.join(PROJECT, "tools", "dgfa_recovery.sh")).read()
    assert "training.lock" in text
    code_lines = [ln for ln in text.splitlines()
                  if ln.strip() and not ln.strip().startswith("#")]
    code = "\n".join(code_lines)
    for cmd in ("pkill", "killall", "kill -9", "killall -9"):
        assert cmd not in code
