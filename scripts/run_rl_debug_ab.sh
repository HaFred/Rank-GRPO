#!/usr/bin/env bash
# Reference run_rl.sh with A/B debug metrics enabled.
# Mirrors run_rl.sh but calls debug_run_ab.py which monkey-patches
# RankGRPOTrainer._compute_loss to log dbg/... metrics matching the
# verl rankgrpo_ppo_loss instrumentation.

set -euo pipefail
clear
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}"
export RANK_GRPO_ENV="${RANK_GRPO_ENV:-/home/dyvm6xra/dyvm6xrauser45/miniconda3/envs/rank-grpo}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
export PATH="${RANK_GRPO_ENV}/bin:${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export DS_IGNORE_CUDA_DETECTION=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export DBG_LOG_FIRST_N="${DBG_LOG_FIRST_N:-500}"

N_GPUS="${N_GPUS:-2}"
# Qwen2.5-0.5B: num_heads=14 → vLLM tensor_parallel_size must divide 14 (e.g. 2, not 4).
VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-2}"
AB_MAX_STEPS="${AB_MAX_STEPS:-300}"

ACCELERATE_BIN="${ACCELERATE_BIN:-${RANK_GRPO_ENV}/bin/accelerate}"
DATA_DIR="${DATA_DIR:-/home/dyvm6xra/dyvm6xrauser45/fred/local_backup/rankgrpo_data_ckpts}"
SAVE_STEPS="${SAVE_STEPS:-200}"
TOPK_CHECKPOINTS="${TOPK_CHECKPOINTS:-3}"
TOPK_METRIC="${TOPK_METRIC:-eval_reward_total}"

# Use debug_run_ab.py instead of train_rank_grpo.py — it imports and
# monkey-patches RankGRPOTrainer before calling main().
"${ACCELERATE_BIN}" launch \
  --config_file configs/qwen25_0.5b_grpo.yaml \
  --num_processes "${N_GPUS}" \
  /home/dyvm6xra/dyvm6xrauser45/fred/local_backup/Rank-GRPO/debug_run_ab.py \
  --train_path "${DATA_DIR}/processed_datasets/grpo/grpo_dataset" \
  --val_path "${DATA_DIR}/processed_datasets/sft_dataset" \
  --model_name "${DATA_DIR}/Qwen2.5-0.5B-Instruct" \
  --sft_checkpoint 1500 \
  --reward_func exp_inf \
  --mu 1 \
  --lr 1e-6 \
  --kl_beta 1e-3 \
  --adam_beta1 0.9 \
  --adam_beta2 0.99 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 16 \
  --val_max_samples 1600 \
  --no-val_shuffle \
  --num_train_epochs 1 \
  --max_steps "${AB_MAX_STEPS}" \
  --gradient_accumulation_steps 6 \
  --save_strategy steps \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps 10 \
  --topk_checkpoints "${TOPK_CHECKPOINTS}" \
  --topk_metric "${TOPK_METRIC}" \
  --gradient_checkpointing \
  --use_vllm \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.25 \
  --vllm_tensor_parallel_size "${VLLM_TENSOR_PARALLEL_SIZE}" \
  --max_prompt_length 2048 \
  --max_completion_length 1024 \
  --num_generations 8 \
  --seed 3407 \
  --bf16 \
  --report_to tensorboard \
  --wandb_project rank_grpo \
  --catalog_path "${DATA_DIR}/processed_datasets/gt_catalog.pkl" \
  2>&1 | tee logs/trl_debug_ab_gpus"${CUDA_VISIBLE_DEVICES}".log
