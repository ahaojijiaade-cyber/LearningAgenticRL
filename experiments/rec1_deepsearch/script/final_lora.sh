#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to Qwen3-4B-Instruct-2507}"
: "${SFT_DATASET:?Set SFT_DATASET to the teacher-trajectory JSONL file}"
: "${SFT_OUTPUT_DIR:?Set SFT_OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES="${SFT_GPUS:-0,1,2,3,4,5,6,7}" \
NPROC_PER_NODE="${SFT_NPROC:-8}" \
swift sft \
--model "$MODEL_PATH" \
--dataset "$SFT_DATASET" \
--tuner_type lora \
--per_device_train_batch_size 1 \
--per_device_eval_batch_size 1 \
--output_dir "$SFT_OUTPUT_DIR" \
--enable_dft_loss true \
--num_train_epochs 5 \
--lorap_lr_ratio 10 \
--save_steps 20 \
--eval_steps 20 \
--save_total_limit 2 \
--logging_steps 10 \
--seed 42 \
--max_length 25600 \
--learning_rate 1e-4 \
--init_weights true \
--lora_rank 8 \
--lora_alpha 32 \
--adam_beta1 0.9 \
--adam_beta2 0.95 \
--adam_epsilon 1e-08 \
--weight_decay 0.1 \
--gradient_accumulation_steps "${SFT_GRAD_ACCUM:-2}" \
--max_grad_norm 1 \
--lr_scheduler_type cosine \
--warmup_ratio 0.05 \
--warmup_steps 0 \
--gradient_checkpointing true \
--deepspeed zero3
