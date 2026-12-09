#!/usr/bin/env bash
# Qwen3.8-27B (Q8_0, fused projections) on 4x RTX 2080 Ti, tensor parallel, custom llama.cpp (branch imi-decode)
# 16 parallel slots sharing one 128K KV pool (--kv-unified): one user can still use the full 128K context.
CTX=${CTX:-131072}
NP=${NP:-16}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
export LLAMA_STATE_BF16=1 LLAMA_LOGITS_TOPK=64
# IMI sparse decode attention (dense below LLAMA_SPARSE_MIN_CTX tokens of context)
export LLAMA_SPARSE_DECODE=${LLAMA_SPARSE_DECODE-imi} LLAMA_IMI_DECODE_M=${LLAMA_IMI_DECODE_M:-1730} LLAMA_SPARSE_MIN_CTX=${LLAMA_SPARSE_MIN_CTX:-32768}
exec ~/llm/llama.cpp/build-imi/bin/llama-server \
  -m ~/models/qwen3.8-27b/Qwen3.8-27B-Q8_0-fused.gguf \
  --alias qwen3.8-27b \
  -sm tensor -fa on -ngl 99 \
  -c "$CTX" -np "$NP" --kv-unified \
  --jinja \
  --host "$HOST" --port "$PORT"
