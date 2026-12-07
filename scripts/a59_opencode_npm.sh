set -euo pipefail
cd /root/autodl-tmp/airline
run=$(mktemp -d "$PWD/runs/opencode/npm-v2-XXXXXX")
printf '%s\n' "$run" > runs/opencode/latest-v2.txt
prefix=$PWD/tools/opencode
mkdir -p "$prefix/bin" "$run/client"
model=/root/autodl-tmp/models/Qwen2.5-7B-Instruct/a09a35458c702b33eeacc393d103063234e8bc28
test -s "$model/config.json"
if ! curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null; then
 CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup /root/autodl-tmp/env/bin/python -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name qwen7b --host 127.0.0.1 --port 8000 --seed 42 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --dtype bfloat16 --max-model-len 24576 --max-num-seqs 8 --gpu-memory-utilization 0.5 > "$run/vllm.log" 2>&1 </dev/null &
 echo "$!" > "$run/vllm.pid"
fi
package=/@opencode/cli-linux-x64-baseline/-/cli-linux-x64-baseline-2.4.4.tgz
expected=EdeFjxgx6zEzMdFj2Q30Xo/EpDz8C39KYltiCQahbnuo/JiUWl7ykmVHeqVtHBB4/u+W4fAvCQXYj6CBNUJcxg==
for registry in https://registry.npmjs.org https://registry.npmmirror.com; do
 echo "Downloading $registry$package"
 if curl -fLsS --connect-timeout 15 --max-time 150 "$registry$package" -o "$run/opencode.tar.gz" && [ "$(openssl dgst -sha512 -binary "$run/opencode.tar.gz" | openssl base64 -A)" = "$expected" ]; then printf '%s\n' "$registry$package" > "$run/download-source.txt"; break; fi
done
test -s "$run/download-source.txt"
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
