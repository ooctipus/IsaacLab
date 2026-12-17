#!/bin/bash
# G1 rough NaN repro on one L40: rsl_rl Isaac-Velocity-Rough-G1 on Newton MJWarp, main vs the #9270 commit, several seeds.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD; OUT=$ROOT/nvbug_g1/out; mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
R9270=$ROOT/../r9270
git -C "$ROOT" fetch -q https://github.com/isaac-sim/IsaacLab.git 2578a6a6f98fbea33ebcdf3eb66b94a51639ca7b 2>/dev/null || git -C "$ROOT" fetch -q origin
git -C "$ROOT" worktree add -q --detach "$R9270" 2578a6a6f9 && (cd "$R9270" && uv sync --locked -q --extra rsl-rl) > "$OUT/sync.log" 2>&1 || { tail "$OUT/sync.log"; exit 1; }
run() { # name dir envs iters seed
  local o="$OUT/$1.log"
  (cd "$2" && uv run --no-sync python scripts/benchmarks/training.py --rl_library rsl_rl --task Isaac-Velocity-Rough-G1 \
    --num_envs $3 --max_iterations $4 --seed $5 physics=newton_mjwarp) > "$o" 2>&1
  local rc=$?
  echo "$1 rc=$rc $(grep -m1 -oE '[A-Za-z]*Error: .{0,160}' "$o") $(grep -m1 -E '^ *total_fps' "$o" | tr -s ' ') $(grep -E '^ *reward ' "$o" | tr -s ' ')" | tee -a "$OUT/results.txt"
  [ $rc -ne 0 ] && { echo "--- tail $1"; grep -vE '^\s*$' "$o" | tail -40; }
}
for seed in 42 1 2 3; do for n in 16384 4096; do
  run r9270_${n}_s$seed "$R9270" $n 10 $seed
  run main_${n}_s$seed "$ROOT" $n 10 $seed
done; done
run r9270_16384_long "$R9270" 16384 300 42
run main_16384_long "$ROOT" 16384 300 42
echo "=== RESULTS"; cat "$OUT/results.txt"
