#!/bin/bash
# usage: sweep.sh FILE [MAXJOBS=16] -- each line: NAME ARGS...  (at most MAXJOBS concurrent)
# Uses CUDA MPS so tiny-model kernels from concurrent runs overlap (~1.7x throughput vs time-slicing).
# 16 jobs is the ceiling: ~1GB RAM each, 24 jobs thrashed the 30GB box and stalled.
# Random-depth runs (--rand_repeats) compile one graph per depth and need more RAM: use 12. Container limit 29.2GB; OOM kills are silent (see /sys/fs/cgroup/memory.events).
cd "$(dirname "$0")/.."
source /venv/main/bin/activate >/dev/null
export TORCHINDUCTOR_COMPILE_THREADS=1 WANDB_MODE=${WANDB_MODE:-offline}
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -f nvidia-cuda-mps-control >/dev/null || nvidia-cuda-mps-control -d
max=${2:-16}
while read -r name args; do
  [ -z "$name" ] && continue
  [[ "$name" == \#* ]] && continue
  [ -e "experiments/results/$name.json" ] && continue   # already done: re-running a sweep file only redoes failures
  pgrep -f -- "--name $name " >/dev/null && continue    # still running from an earlier launch
  while [ "$(jobs -rp | wc -l)" -ge "$max" ]; do wait -n; done
  python experiments/lab.py --name "$name" $args > "experiments/logs/$name.log" 2>&1 &
done < "$1"
wait
