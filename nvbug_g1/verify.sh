#!/bin/bash
# G1 hand armature 0.02 verification (scratch, not for merge): Isaac-Velocity-Rough-G1, 5,000 iterations, one seed per GPU.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD; OUT=$ROOT/nvbug_g1/out; mkdir -p "$OUT"; ITERS=${ITERS:-5000}
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader; echo "nproc=$(nproc) head=$(git rev-parse --short HEAD)"
NG=$(nvidia-smi -L | wc -l)
(cd "$ROOT" && uv sync --locked -q --extra rsl-rl) || exit 1
run() { # name gpu seed
  local o="$OUT/$1.log"
  CUDA_VISIBLE_DEVICES=$2 OMP_NUM_THREADS=8 uv run --no-sync python scripts/benchmarks/training.py --rl_library rsl_rl \
    --task Isaac-Velocity-Rough-G1 --num_envs 4096 --max_iterations $ITERS --seed $3 physics=newton_mjwarp > "$o" 2>&1
  local rc=$?
  local it=$(grep -oE 'Learning iteration [0-9]+' "$o" | tail -1 | grep -oE '[0-9]+')
  echo "$1 seed=$3 rc=$rc last_iter=$it qacc_warn=$(grep -ci 'qacc' "$o") $(grep -m1 -oE 'ValueError: .{0,80}' "$o") $(grep -E '^ *reward ' "$o" | tail -1 | tr -s ' ')" | tee -a "$OUT/results.txt"
  echo "--- $1 final iteration"; grep -nE "(error_vel|terrain_levels|Episode_Termination|[Rr]eward|episode length|action std|[Ii]teration)" "$o" | tail -25 | cut -d: -f2- | sed 's/^ *//' 
  [ $rc -ne 0 ] && { echo "--- tail $1"; grep -i qacc "$o" | sort | uniq -c | head -5; grep -vE '^\s*$' "$o" | tail -15; }
}
seeds=(42 1 2 3 4 5 6 7)
i=0; for s in "${seeds[@]}"; do run R$s $((i % NG)) $s & i=$((i+1)); [ $((i % NG)) -eq 0 ] && wait; done; wait
echo "=== RESULTS"; sort "$OUT/results.txt"
