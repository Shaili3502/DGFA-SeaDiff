"""Select the resume checkpoint for DGFA-SeaDiff recovery (read-only).

Discovery order (never modifies anything):
  1. <checkpoint_dir>/last.pt — validate it.
  2. Otherwise newest valid checkpoint_iter_NNNNNN.pt (descending N).
  3. Otherwise FRESH start (no --resume).

Validation: torch.load succeeds AND value is a dict AND it contains a
non-empty model_state_dict AND an int iteration. Anything else (truncated
file from a power cut mid-write, unpickling error, wrong schema) = invalid.

Completion: if selected iteration >= --iteration-max, report COMPLETE
(caller must NOT launch training).

Output protocol (machine-readable, single line on stdout):
  RESUME:<absolute checkpoint path>:<iteration>
  FRESH
  COMPLETE:<iteration>

All human diagnostics go to stderr. Exit code is always 0 unless the
checkpoint directory itself is missing/unreadable (exit 2).
"""

import argparse
import os
import re
import sys

NUMBERED_RE = re.compile(r"^checkpoint_iter_(\d+)\.pt$")


def validate_checkpoint(path):
    """Return (ok, iteration_or_error). Read-only."""
    import torch

    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # truncated / corrupt / unpicklable
        return False, f"{type(e).__name__}: {e}"
    if not isinstance(data, dict):
        return False, f"not a dict ({type(data).__name__})"
    msd = data.get("model_state_dict")
    if not isinstance(msd, dict) or len(msd) == 0:
        return False, "missing/empty model_state_dict"
    it = data.get("iteration")
    if not isinstance(it, int):
        return False, f"bad iteration ({it!r})"
    return True, it


def main():
    ap = argparse.ArgumentParser(description="Select resume checkpoint.")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--iteration-max", type=int, required=True)
    args = ap.parse_args()

    ckpt_dir = os.path.abspath(args.checkpoint_dir)
    if not os.path.isdir(ckpt_dir):
        print(f"ERROR: checkpoint dir missing: {ckpt_dir}", file=sys.stderr)
        return 2

    candidates = []
    last = os.path.join(ckpt_dir, "last.pt")
    if os.path.isfile(last):
        candidates.append(last)
    numbered = []
    for fname in os.listdir(ckpt_dir):
        m = NUMBERED_RE.match(fname)
        if m:
            numbered.append((int(m.group(1)), os.path.join(ckpt_dir, fname)))
    for _, path in sorted(numbered, reverse=True):
        if path not in candidates:
            candidates.append(path)

    if not candidates:
        print("no checkpoints found; fresh start", file=sys.stderr)
        print("FRESH")
        return 0

    for path in candidates:
        ok, info = validate_checkpoint(path)
        if ok:
            print(f"selected {path} iteration={info}", file=sys.stderr)
            if info >= args.iteration_max:
                print(f"training already complete at iteration {info}", file=sys.stderr)
                print(f"COMPLETE:{info}")
            else:
                print(f"RESUME:{path}:{info}")
            return 0
        print(f"rejecting invalid checkpoint {path}: {info}", file=sys.stderr)

    print("no valid checkpoint; fresh start", file=sys.stderr)
    print("FRESH")
    return 0


if __name__ == "__main__":
    sys.exit(main())
