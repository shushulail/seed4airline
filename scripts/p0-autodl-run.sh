#!/usr/bin/env bash
set -u
cd /root/autodl-tmp/airline || exit 1
nvidia-smi -L || exit 1
run=$(mktemp -d /root/autodl-tmp/airline/runs/p0/blackwell-gpu-XXXXXX) || exit 1
printf '%s\n' "$run" > /root/autodl-tmp/airline-p0-gpu-current.txt
exec >> "$run/probe.log" 2>&1
date -Is > "$run/started.txt"
printf '%s\n' 'GPU rate CNY 16.72/hour, existing data disk CNY 0.33/day' > "$run/cost.txt"
cp /root/autodl-tmp/airline-p0-preflight-current.txt "$run/upstream-preflight.txt"
cp /root/autodl-tmp/airline-p0-nogpu-current.txt "$run/upstream-environment.txt"
cp configs/p0/blackwell-requirements.txt "$run/requirements-input.txt"
nvidia-smi > "$run/initial-nvidia-smi.log" 2>&1
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy NO_PROXY=127.0.0.1,localhost LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONUNBUFFERED=1 timeout --kill-after=30s 28m /root/autodl-tmp/env/bin/python scripts/p0_blackwell.py probe /root/autodl-tmp/models --output "$run/artifacts"
rc=$?
printf '%s exit=%s\n' "$(date -Is)" "$rc" | tee "$run/status.txt"
sync
/usr/bin/shutdown +4
exit "$rc"
