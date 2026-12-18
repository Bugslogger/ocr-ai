#!/usr/bin/env bash
set -euo pipefail
# Load the environment explicitly before invoking this script. No secrets printed.
: "${QWEN_MODEL_REVISION:?Set the immutable baseline Qwen revision before launch}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
model="${QWEN_MODEL_ID:-Qwen/Qwen2.5-14B-Instruct-1M}"
args=(serve "$model" --revision "$QWEN_MODEL_REVISION"
  --tokenizer-revision "$QWEN_MODEL_REVISION"
  --served-model-name "${VLLM_MODEL_ID:-$model}"
  --dtype bfloat16 --tensor-parallel-size 1
  --max-model-len "${QWEN_MAX_CONTEXT_TOKENS:-32768}"
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-1}"
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.80}"
  --enable-prefix-caching --generation-config vllm
  --host 127.0.0.1 --port 8001)
# VLLM_API_KEY is consumed directly by vLLM, avoiding secrets in process arguments.
exec vllm "${args[@]}"
