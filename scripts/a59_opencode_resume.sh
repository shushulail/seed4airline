cd /root/autodl-tmp/airline
if grep -q '^A59_OPENCODE_VERIFIED$' runs/opencode/setup-v2.log; then tail -n 6 runs/opencode/setup-v2.log; exit 0; fi
for i in $(seq 1 90); do if ! pgrep -f '^curl .*opencode[.]ai/update/api/' >/dev/null; then break; fi; sleep 3; done
if grep -q '^A59_OPENCODE_VERIFIED$' runs/opencode/setup-v2.log; then tail -n 6 runs/opencode/setup-v2.log; exit 0; fi
set -euo pipefail
cd /root/autodl-tmp/airline
run=$(cat runs/opencode/latest-v2.txt)
printf '%s\n' "$run" > runs/opencode/latest-v2.txt
prefix=$PWD/tools/opencode
mkdir -p "$prefix/bin" "$run/client"
model=/root/autodl-tmp/models/Qwen2.5-7B-Instruct/a09a35458c702b33eeacc393d103063234e8bc28
test -s "$model/config.json"
if ! curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null; then
 CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup /root/autodl-tmp/env/bin/python -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name qwen7b --host 127.0.0.1 --port 8000 --seed 42 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --dtype bfloat16 --max-model-len 24576 --max-num-seqs 8 --gpu-memory-utilization 0.5 > "$run/vllm.log" 2>&1 </dev/null &
 echo "$!" > "$run/vllm.pid"
fi
url=https://opencode.ai/update/api/latest/cli/opencode/opencode-linux-x64-baseline.tar.gz
if ! tar -tzf "$run/opencode.tar.gz" >/dev/null 2>&1; then curl -fLsS --connect-timeout 20 --max-time 480 -C - "$url" -o "$run/opencode.tar.gz"; fi
sha256sum "$run/opencode.tar.gz" > "$run/download.sha256"
binentry=$(tar -tzf "$run/opencode.tar.gz" | awk -F/ '$NF=="opencode" { print }')
tar -xOzf "$run/opencode.tar.gz" "$binentry" > "$prefix/bin/opencode.new"
chmod 755 "$prefix/bin/opencode.new"
"$prefix/bin/opencode.new" --version | tee "$run/version.txt"
mv -f "$prefix/bin/opencode.new" "$prefix/bin/opencode"
rm -- "$run/opencode.tar.gz"
cat > "$prefix/opencode.json" <<'OCJSON'
{"$schema":"https://opencode.ai/config.json","model":"a59/qwen7b","providers":{"a59":{"package":"@opencode/ai/providers/openai-compatible","settings":{"baseURL":"http://127.0.0.1:8000/v1"},"models":{"qwen7b":{"modelID":"qwen7b","name":"Qwen2.5 7B Instruct","capabilities":{"tools":false},"limit":{"context":24576,"output":4096}}}}}}
OCJSON
for n in $(seq 1 50); do if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/v1/models > "$run/models.json" 2>/dev/null; then break; fi; sleep 3; done
test -s "$run/models.json"
cd "$run/client"
OPENCODE_CONFIG="$prefix/opencode.json" timeout 150 "$prefix/bin/opencode" run --standalone --archived --model a59/qwen7b 'Reply only with A59_OPENCODE_OK.' 2>&1 | tee "$run/probe.log"
grep -q A59_OPENCODE_OK "$run/probe.log"
echo A59_OPENCODE_VERIFIED
