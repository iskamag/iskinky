#!/bin/sh
# Run a local python file in the `arousal` Colab kernel, retrying connection drops.
#
#   tools/mi/colab_exec.sh /path/to/script.py [expected-marker]
#
# Colab's websocket drops on a fraction of executions ("Connection was lost") and the cell may
# or may not have run, so a launch is only accepted once its marker shows up. Each retry repeats
# the whole cell; keep cells idempotent (launches use `rm -f LOG` + nohup).
set -u
file=$1
marker=${2:-}
tries=${3:-6}
i=0
while [ "$i" -lt "$tries" ]; do
  i=$((i + 1))
  out=$(timeout 120 colab exec -s arousal -f "$file" --timeout 100 2>&1)
  if [ -z "$marker" ]; then
    printf '%s\n' "$out"
    exit 0
  fi
  if printf '%s' "$out" | grep -q "$marker"; then
    printf '%s\n' "$out" | tail -3
    exit 0
  fi
  printf '[retry %s/%s] %s\n' "$i" "$tries" "$(printf '%s' "$out" | tail -1)"
  sleep 3
done
echo "colab_exec: marker '$marker' never appeared" >&2
exit 1
