set -euo pipefail
cd /root/autodl-tmp/airline
run=$(ls -dt runs/p1/behavior-rollouts-* | head -1)
case "$run" in "$PWD"/runs/p1/behavior-*) ;; *) exit 60;; esac
if screen -ls | grep -q '\.p1-behavior[[:space:]]'; then screen -ls; exit 0; fi
relative=$(realpath --relative-to "$PWD" "$run")
old=$(pgrep -f "^\.\./env/bin/python -u scripts/p1_behavior\.py --run $relative$" || true)
if [ -n "$old" ]; then
  test "$(printf '%s\n' "$old" | wc -l)" -eq 1
  children=$(pgrep -P "$old" -f '^.*/env/bin/python -m vllm\.entrypoints\.openai\.api_server .*--port 801[01] ' || true)
  printf 'Migrating collector pid=%s; servers=%s\n' "$old" "$children" | tee -a "$run/migration.log"
  kill -TERM "$old" 2>/dev/null || true
  for child in $children; do kill -TERM -- "-$child" 2>/dev/null || true; done
  for n in $(seq 1 25); do
    busy=0
    for child in $children; do if kill -0 -- "-$child" 2>/dev/null; then busy=1; fi; done
    if [ "$busy" -eq 0 ] && flock -n runs/p1/.behavior-rollouts.lock true; then break; fi
    sleep 1
  done
  for child in $children; do if kill -0 -- "-$child" 2>/dev/null; then kill -KILL -- "-$child" 2>/dev/null || true; fi; done
fi
flock -n runs/p1/.behavior-rollouts.lock true
find "$run/raw" -name '*.json' | wc -l | tee -a "$run/migration.log"
bash scripts/p1_behavior_daemon.sh "$run"
screen -ls
