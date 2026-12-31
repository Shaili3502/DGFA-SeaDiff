#!/usr/bin/env bash
###############################################################################
# DGFA-SeaDiff power-cut recovery — PROJECT-SPECIFIC, no side effects outside it.
#
# ACTIVE EXPERIMENT: A7 Full-EUVP (configs/run_A7_all_EUVP.yml).
#   A6 (configs/run_A6_improved.yml, results/run_A6_improved/) is a PRESERVED
#   controlled experiment: this script MUST NEVER read, write, or launch A6.
#   Historical A6 mentions below refer only to that preservation note.
#
# Flow after reboot:
#   verify project dir / venv / GPU / CUDA
#   -> pick resume checkpoint (last.pt validated, else newest numbered, else fresh)
#   -> if stored iteration >= ITERATION_MAX: log COMPLETE, launch nothing
#   -> if tmux session "shaili" exists: reuse it, launch nothing
#   -> else create detached "shaili" running training (fresh or --resume)
#
# SAFETY:
#   * Default mode is DRY-RUN (also: --dry-run / no args): verifies everything,
#     logs what WOULD happen, but never creates a tmux session and never
#     launches training.
#   * Pass --live to actually create the session / launch training
#     (used by the systemd unit only).
#   * Test tmux logic with a DIFFERENT name:
#       DGFA_TMUX_SESSION=dgfa_test_xxx ./tools/dgfa_recovery.sh --live
#     NEVER test with the real "shaili" session while OpenCode lives in it.
#   * No pkill/killall/kill of any kind. No other project touched.
#   * results/run_A6_improved and results/run_A6_final are preserved history
#     and are never read or written here.
###############################################################################
set -u

PROJECT_DIR="${DGFA_PROJECT_DIR:-/home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff}"
VENV_PY="${DGFA_VENV_PY:-$PROJECT_DIR/venv/bin/python}"
# ACTIVE A7 path. A6 (run_A6_improved) is preserved history — never default here.
CONFIG_REL="${DGFA_CONFIG:-configs/run_A7_all_EUVP.yml}"
SESSION="${DGFA_TMUX_SESSION:-shaili}"
DEVICE="${DGFA_DEVICE:-cuda:0}"
MODE="dry-run"
LOCK_FILE="${DGFA_LOCK_FILE:-$PROJECT_DIR/results/run_A7_all_EUVP/logs/recovery.lock}"

# Explicit safe-test modes: default / --dry-run / --test never launch training.
# Only --live launches (systemd path only).
for _arg in "${@:-}"; do
  case "$_arg" in
    --live) MODE="live"; break ;;
    --dry-run|--test|--dryrun) MODE="dry-run"; ;;
  esac
done

CONFIG="$PROJECT_DIR/$CONFIG_REL"
# ACTIVE A7 directories. Do NOT point these at run_A6_improved (preserved).
CKPT_DIR="$PROJECT_DIR/results/run_A7_all_EUVP/checkpoints"
RECOVERY_LOG="$PROJECT_DIR/results/run_A7_all_EUVP/logs/recovery.log"

log() { # log <message> — timestamped, to recovery.log AND stdout
  local msg="[$(date -u +%FT%TZ)] $1"
  mkdir -p "$(dirname "$RECOVERY_LOG")"
  echo "$msg" | tee -a "$RECOVERY_LOG"
}

fail() { log "FAIL: $1"; exit 1; }

log "=== DGFA-SeaDiff recovery start (mode=$MODE session=$SESSION) ==="

# 0. Single-flight guard (stale lock from a power cut is harmless: flock
#    locks are released by the kernel when the holder dies).
mkdir -p "$(dirname "$LOCK_FILE")"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then log "another recovery instance holds the lock; exiting"; exit 0; fi

# 1. Project directory -------------------------------------------------------
[ -d "$PROJECT_DIR" ] || fail "project dir missing: $PROJECT_DIR"
[ -f "$PROJECT_DIR/train.py" ] || fail "train.py missing in $PROJECT_DIR"
log "OK: project dir $PROJECT_DIR"

# 2. Venv python --------------------------------------------------------------
[ -x "$VENV_PY" ] || fail "venv python not executable: $VENV_PY"
"$VENV_PY" -c "import sys; print('venv python', sys.version.split()[0])" \
  || fail "venv python cannot run"
log "OK: venv python $VENV_PY"

# 3. GPU present (read-only nvidia-smi), with bounded boot-wait -----------------
# Driver may lag userspace right after boot: retry patiently (default 10 min
# total) instead of failing fast. Sleeps keep this a slow poll, never a spin.
# Test knobs: DGFA_GPU_WAIT_SECS / DGFA_GPU_RETRIES.
GPU_WAIT_SECS="${DGFA_GPU_WAIT_SECS:-15}"
GPU_RETRIES="${DGFA_GPU_RETRIES:-40}"
if ! command -v nvidia-smi >/dev/null 2>&1; then fail "nvidia-smi not found"; fi
GPU_LINE=""
for ((try = 1; try <= GPU_RETRIES; try++)); do
  GPU_LINE="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
  [ -n "$GPU_LINE" ] && break
  [ "$try" -eq 1 ] && log "GPU not visible yet; waiting up to $((GPU_RETRIES * GPU_WAIT_SECS))s ..."
  sleep "$GPU_WAIT_SECS"
done
[ -n "$GPU_LINE" ] || fail "no GPU visible to nvidia-smi after $((GPU_RETRIES * GPU_WAIT_SECS))s"
log "OK: GPU detected: $GPU_LINE"

# 4. CUDA via project venv (read-only, short-lived python), same boot-wait -----
CUDA_NAME=""
for ((try = 1; try <= GPU_RETRIES; try++)); do
  CUDA_NAME="$("$VENV_PY" -c \
    "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" \
    2>/dev/null && "$VENV_PY" -c \
    "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null)"
  [ -n "$CUDA_NAME" ] && break
  [ "$try" -eq 1 ] && log "CUDA not ready yet; waiting up to $((GPU_RETRIES * GPU_WAIT_SECS))s ..."
  sleep "$GPU_WAIT_SECS"
done
[ -n "$CUDA_NAME" ] || fail "CUDA not available through project venv after wait"
log "OK: CUDA device 0: $CUDA_NAME"

# 5. Config + ITERATION_MAX ------------------------------------------------------
[ -f "$CONFIG" ] || fail "config missing: $CONFIG"
ITER_MAX="$("$VENV_PY" - "$CONFIG" <<'EOF' 2>/dev/null
import re,sys
text = open(sys.argv[1]).read()
m = re.search(r'^\s*ITERATION_MAX\s*:\s*(\d+)', text, re.M)
print(m.group(1) if m else '')
EOF
)"
[ -n "$ITER_MAX" ] || fail "cannot parse ITERATION_MAX from $CONFIG"
log "OK: config $CONFIG_REL ITERATION_MAX=$ITER_MAX"

# 6. Checkpoint discovery (read-only validation) ----------------------------------
SELECT_OUT="$("$VENV_PY" "$PROJECT_DIR/tools/select_resume_checkpoint.py" \
  --checkpoint-dir "$CKPT_DIR" --iteration-max "$ITER_MAX" 2>>"$RECOVERY_LOG" \
  | tail -n 1)"
log "checkpoint selector -> $SELECT_OUT"

case "$SELECT_OUT" in
  COMPLETE:*)
    log "training already complete (iteration ${SELECT_OUT#COMPLETE:}). Launching nothing."
    log "=== recovery done: already complete ==="
    exit 0
    ;;
  RESUME:*)
    REST="${SELECT_OUT#RESUME:}"
    RESUME_CKPT="${REST%:*}"
    RESUME_ITER="${REST##*:}"
    TRAIN_CMD="$VENV_PY train.py --config $CONFIG_REL --device $DEVICE --resume $RESUME_CKPT"
    log "resume checkpoint: $RESUME_CKPT (iteration $RESUME_ITER)"
    ;;
  FRESH)
    TRAIN_CMD="$VENV_PY train.py --config $CONFIG_REL --device $DEVICE"
    log "no valid checkpoint: fresh start"
    ;;
  *)
    fail "unexpected selector output: $SELECT_OUT"
    ;;
esac

# 7. tmux session: create ONLY if missing. Never kill/touch existing. ------------
if ! command -v tmux >/dev/null 2>&1; then fail "tmux not installed"; fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  log "tmux session '$SESSION' already exists: reusing, launching nothing."
  log "=== recovery done: session already present ==="
  exit 0
fi
log "tmux session '$SESSION' absent"

# 7b. Duplicate-training fast path: if a training process already holds this
# experiment's lock (e.g. manual launch racing recovery), launch nothing.
# Authoritative guard is train.py's own acquire; this only avoids a redundant
# session. Precise flock probe, no signals, no broad kills.
# ACTIVE A7 lock (A6 training.lock is preserved history, never probed here).
TRAIN_LOCK="$PROJECT_DIR/results/run_A7_all_EUVP/training.lock"
if [ -f "$TRAIN_LOCK" ] && ! flock -n "$TRAIN_LOCK" true 2>/dev/null; then
  log "training.lock held by a running training process: launching nothing."
  log "=== recovery done: training already running ==="
  exit 0
fi

if [ "$MODE" != "live" ]; then
  log "DRY-RUN: would create tmux session '$SESSION' and run: $TRAIN_CMD"
  log "=== recovery dry-run done (no session created, no training launched) ==="
  exit 0
fi

# 8. Live launch (systemd path only): detached session, logs to training log ----
# ACTIVE A7 log dir (A6 logs are preserved history, never written here).
TRAIN_LOG="$PROJECT_DIR/results/run_A7_all_EUVP/logs/training_recovery_$(date -u +%Y%m%dT%H%M%SZ).log"
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" \
  "$TRAIN_CMD >>\"$TRAIN_LOG\" 2>&1" \
  || fail "could not create tmux session '$SESSION'"
log "created tmux session '$SESSION'; training launched (log: $TRAIN_LOG)"
log "command: $TRAIN_CMD"
log "=== recovery done: training launched ==="
exit 0
