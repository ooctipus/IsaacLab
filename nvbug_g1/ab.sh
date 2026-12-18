#!/bin/bash
# G1 rough NaN: as-is vs MJWarp clamp check disabled vs hand armature raised; one run per GPU, in parallel.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD; OUT=$ROOT/nvbug_g1/out; mkdir -p "$OUT"; ITERS=${ITERS:-3000}
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader; echo "nproc=$(nproc)"
NG=$(nvidia-smi -L | wc -l)
mk() { # name: copy of the checkout with its own venv
  local d=$ROOT/../v_$1; git -C "$ROOT" worktree add -q --detach "$d" HEAD
  (cd "$d" && uv sync --locked -q --extra rsl-rl) > "$OUT/sync_$1.log" 2>&1 || { tail "$OUT/sync_$1.log"; exit 1; }
  echo "$d"
}
ONLY=${1:-}; SEED_ONLY=${2:-}
A=$ROOT; (cd "$A" && uv sync --locked -q --extra rsl-rl)
B=$ROOT; [ -z "$ONLY" ] || [ "$ONLY" = B ] && B=$(mk clampoff)
[ "$B" != "$ROOT" ] && { F=$(cd "$B" && uv run --no-sync python -c "import mujoco_warp._src.derivative as m;print(m.__file__)")
python3 - "$F" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "      if jnt_force <= actfrcrange[0] or jnt_force >= actfrcrange[1]:\n        return True"
assert s.count(old) == 1; p.write_text(s.replace(old, old.replace("return True", "return False"))); print("patched", p)
PY
}
C=$ROOT; [ -z "$ONLY" ] || [ "$ONLY" = C ] && { C=$(mk handarm)
python3 - "$C/source/isaaclab_assets/isaaclab_assets/robots/unitree.py" <<'PY'
import sys, pathlib, re
p = pathlib.Path(sys.argv[1]); s = p.read_text()
start = s.index('"arms": ImplicitActuatorCfg('); end = s.index('"""Configuration for the Unitree G1 Humanoid robot."""')
seg = s[start:end]; new, n = re.subn(r'(_joint": )0\.001', r'\g<1>0.02', seg)
assert n == 7, n; p.write_text(s[:start] + new + s[end:]); print("hand armature 0.001 -> 0.02 on", n, "patterns")
PY
}
run() { # name dir gpu seed
  local o="$OUT/$1.log"
  (cd "$2" && CUDA_VISIBLE_DEVICES=$3 OMP_NUM_THREADS=8 uv run --no-sync python scripts/benchmarks/training.py --rl_library rsl_rl \
    --task Isaac-Velocity-Rough-G1 --num_envs 4096 --max_iterations $ITERS --seed $4 physics=newton_mjwarp) > "$o" 2>&1
  local rc=$?
  local it=$(grep -oE 'Learning iteration [0-9]+' "$o" | tail -1 | grep -oE '[0-9]+')
  echo "$1 rc=$rc last_iter=$it badqacc=$(grep -ci 'badqacc\|bad qacc\|acceleration' "$o") $(grep -m1 -oE 'ValueError: .{0,120}' "$o") $(grep -E '^ *reward ' "$o" | tr -s ' ')" | tee -a "$OUT/results.txt"
  [ $rc -ne 0 ] && { echo "--- tail $1"; grep -vE '^\s*$' "$o" | tail -40; }
}
jobs=("A1 $A 42" "A2 $A 1" "A3 $A 2" "B1 $B 42" "B2 $B 1" "B3 $B 2" "C1 $C 42" "C2 $C 1")
if [ -n "$ONLY" ]; then d=$A; [ "$ONLY" = B ] && d=$B; [ "$ONLY" = C ] && d=$C; jobs=("$ONLY$SEED_ONLY $d $SEED_ONLY"); fi
i=0; for j in "${jobs[@]}"; do set -- $j; run $1 $2 $((i % NG)) $3 & i=$((i+1)); [ $((i % NG)) -eq 0 ] && wait; done; wait
echo "=== RESULTS"; sort "$OUT/results.txt"
for f in "$OUT"/A1.log "$OUT"/B1.log; do echo "--- $f warnings"; grep -iE "warn.*(qacc|accel|nan)|ValueError" "$f" | sort | uniq -c | head -5; done
