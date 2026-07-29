#!/usr/bin/env bash
set -euo pipefail

: "${SFT_MODEL:?Set SFT_MODEL to the merged SFT model directory}"
: "${GRPO_DATASET:?Set GRPO_DATASET to the RL JSONL file}"
: "${GRPO_OUTPUT_DIR:?Set GRPO_OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:-2,3,4,5,6,7}" \
NPROC_PER_NODE="${TRAIN_NPROC:-6}" \
swift rlhf \
    --rlhf_type grpo \
    --model "$SFT_MODEL" \
    --output_dir "$GRPO_OUTPUT_DIR" \
    --tuner_type lora \
    --reward_funcs deep_search_reward \
    --multi_turn_scheduler deep_search_scheduler \
    --max_turns "${MAX_TURNS:-28}" \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host "${ROLLOUT_HOST:-127.0.0.1}" \
    --vllm_server_port "${ROLLOUT_PORT:-9122}" \
    --vllm_server_timeout "${ROLLOUT_TIMEOUT:-600}" \
    --vllm_server_pass_dataset true \
    --torch_dtype bfloat16 \
    --dataset "$GRPO_DATASET" \
    --overlong_filter true \
    --loss_scale default \
    --split_dataset_ratio 0 \
    --epsilon_high 0.28 \
    --max_completion_length 4096 \
    --max_length 26624 \
    --completion_length_limit_scope total \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --learning_rate "${GRPO_LEARNING_RATE:-1e-5}" \
    --gradient_accumulation_steps 1 \
    --steps_per_generation 2 \
    --gradient_checkpointing true \
    --save_steps 30 \
    --overlong_filter true \
    --logging_steps 1 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --warmup_ratio 0.05 \
    --num_generations 6 \
    --temperature 0.8 \
    --deepspeed zero3_offload \
    --log_completions true \
    --log_entropy true \
    --num_iterations 1 \
    --rollout_importance_sampling_mode token_mask











