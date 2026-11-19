#!/bin/bash
# usage: sweep.sh FILE [MAXJOBS=8] -- each line: NAME ARGS...  (at most MAXJOBS concurrent; RAM limit ~31GB)
cd "$(dirname "$0")/.."
source /venv/main/bin/activate >/dev/null
max=${2:-8}
while read -r name args; do
  [ -z "$name" ] && continue
  [[ "$name" == \#* ]] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$max" ]; do wait -n; done
  python experiments/lab.py --name "$name" $args > "experiments/logs/$name.log" 2>&1 &
done < "$1"
wait
