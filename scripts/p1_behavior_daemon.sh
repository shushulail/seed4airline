#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/airline
if [ ! -f /.dockerenv ] && ! grep -q /docker/ /proc/1/cgroup; then echo 'Docker container marker unavailable'; exit 61; fi
command -v screen >/dev/null
command -v flock >/dev/null
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "$#" -eq 0 ]; then set -- "$PWD/runs/p1/behavior-$(date +%Y%m%dT%H%M%S)"; fi
run=$(realpath -m "$1")
case "$run" in "$PWD"/runs/p1/behavior-*) ;; *) echo 'Invalid run path'; exit 62;; esac
previous="$PWD/runs/p1/behavior-rollouts-768"
if [ "$run" = "$previous" ] || [[ "$run" == "$previous"/* ]]; then
  echo "Refusing to write into previous run: $previous" >&2
  exit 64
fi
mkdir -p "$run"
if screen -ls | grep -q '\.p1-behavior[[:space:]]'; then echo 'p1-behavior is already running'; exit 63; fi
{
 date -Is
 hostname
 printf 'runtime=docker\n'
 test ! -f /.dockerenv || printf 'evidence=/.dockerenv\n'
 cat /etc/os-release
 /root/autodl-tmp/env/bin/python --version
 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} >> "$run/runtime.log"
log="$run/screen.log"
screen -dmS p1-behavior -L -Logfile "$log" flock -n "$PWD/runs/p1/.behavior-rollouts.lock" /root/autodl-tmp/env/bin/python -u "$PWD/scripts/p1_behavior.py" --run "$run"
printf 'Run: %s\nScreen: p1-behavior\nLog: %s\n' "$run" "$log"
