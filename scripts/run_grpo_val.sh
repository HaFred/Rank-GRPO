clear
export CUDA_VISIBLE_DEVICES=0,1
export RANK_GRPO_ENV=${RANK_GRPO_ENV:-/home/dyvm6xra/dyvm6xrauser45/miniconda3/envs/rank-grpo}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.2}
export PATH=${RANK_GRPO_ENV}/bin:${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}
export DS_IGNORE_CUDA_DETECTION=1
export VLLM_USE_FLASHINFER_SAMPLER=0
DATA_DIR=/home/dyvm6xra/dyvm6xrauser45/fred/local_backup/rankgrpo_data_ckpts

python eval_grpo_val.py \
--model_name Qwen/Qwen2.5-0.5B-Instruct \
--model_root /home/dyvm6xra/dyvm6xrauser45/fred/local_backup/Rank-GRPO/results/grpo/_home_dyvm6xra_dyvm6xrauser45_fred_local_backup_rankgrpo_data_ckpts_Qwen2.5-0.5B-Instruct_lr1e-06_kl0.001_mu1/checkpoint-7979 \
--dataset_path ${DATA_DIR}/processed_datasets/sft_dataset \
--catalog_path ${DATA_DIR}/processed_datasets/gt_catalog.pkl  \
--wandb_project grpo_eval_val \
--upload_wandb \
--step_interval 200