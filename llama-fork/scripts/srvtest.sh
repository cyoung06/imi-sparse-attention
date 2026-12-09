#!/usr/bin/env bash
# usage: srvtest.sh <label> <extra server args...>
label=$1; shift
cd ~/llm/llama-pp
LLAMA_LOGITS_TOPK=${TOPK:-0} LLAMA_PP_VIEWS=${VIEWS:-2} LLAMA_PP_STATS=1 LLAMA_STATE_BF16=1 LLAMA_PP_REMOTE=listen:5301 ./build/bin/llama-server -m ${STAGE1:-$HOME/models/qwen3.8-27b/pp_stage1.gguf} -sm tensor -fa on -np 128 --kv-unified -c 131072 -b 2048 -ub 512 --jinja --host 0.0.0.0 --port 8080 "$@" > ~/llm/pp_server.log 2>&1 &
SP=$!
for i in $(seq 1 200); do curl -s localhost:8080/health | grep -q "\"ok\"" && break; kill -0 $SP 2>/dev/null || { echo "$label: server died"; tail -5 ~/llm/pp_server.log; exit 1; }; sleep 3; done
[ -n "$SKIP_MT" ] || python3 /tmp/mt.py 2>&1 | cut -c1-200; echo -n "$label: "; timeout 1800 python3 /tmp/parN.py 128 ${NTOK:-400}
grep -aE "avg t_" ~/llm/pp_server.log | tail -4
kill $SP; wait $SP 2>/dev/null
echo DONE
