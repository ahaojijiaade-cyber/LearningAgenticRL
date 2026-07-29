#!/usr/bin/env bash
set -euo pipefail

: "${SFT_MODEL:?Set SFT_MODEL to the merged SFT model directory}"

CUDA_VISIBLE_DEVICES="${ROLLOUT_GPUS:-0,1}" \
swift rollout \
    --model "$SFT_MODEL" \
    --vllm_use_async_engine true \
    --vllm_enable_lora true \
    --multi_turn_scheduler deep_search_scheduler \
    --vllm_max_lora_rank 8 \
    --vllm_tensor_parallel_size "${ROLLOUT_TP:-2}" \
    --vllm_data_parallel_size 1 \
    --vllm_max_model_len "${ROLLOUT_MAX_MODEL_LEN:-32768}" \
    --vllm_gpu_memory_utilization "${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.85}" \
    --max_turns "${MAX_TURNS:-28}" \
    --port "${ROLLOUT_PORT:-9122}"
