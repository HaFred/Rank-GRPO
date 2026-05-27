import json
import os
import re
import shutil
import wandb
from datasets import load_from_disk
from trl import GRPOConfig, RankGRPOTrainer as BaseRankGRPOTrainer
import argparse
from transformers import TrainerCallback

from libs.data import load_catalog
from libs.utils import StepLRSchedulerCallback
from libs.reward_funcs import make_reward_func, make_reward_func_individual
from libs.logs import setup_environment, setup_wandb


def is_resumable_checkpoint(checkpoint_dir: str) -> bool:
    latest_path = os.path.join(checkpoint_dir, "latest")
    if not os.path.isfile(latest_path):
        return False
    with open(latest_path, "r", encoding="utf-8") as f:
        tag = f.read().strip()
    return bool(tag) and os.path.isdir(os.path.join(checkpoint_dir, tag))


def find_latest_resumable_checkpoint(output_dir: str) -> str | None:
    if not os.path.isdir(output_dir):
        return None

    candidates = []
    for name in os.listdir(output_dir):
        match = re.fullmatch(r"checkpoint-(\d+)", name)
        if not match:
            continue
        checkpoint_dir = os.path.join(output_dir, name)
        if os.path.isdir(checkpoint_dir) and is_resumable_checkpoint(checkpoint_dir):
            candidates.append((int(match.group(1)), checkpoint_dir))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


class ResumableRankGRPOTrainer(BaseRankGRPOTrainer):
    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)

        if not self.is_deepspeed_enabled:
            return

        output_dir = os.path.join(
            self._get_output_dir(trial=trial),
            f"checkpoint-{self.state.global_step}",
        )
        if is_resumable_checkpoint(output_dir):
            return

        tag = f"global_step{self.state.global_step}"
        self.accelerator.print(f"DeepSpeed resume payload missing; saving {tag} into {output_dir}")
        self.model_wrapped.save_checkpoint(output_dir, tag=tag)
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process and not is_resumable_checkpoint(output_dir):
            raise RuntimeError(f"DeepSpeed checkpoint payload was not created in {output_dir}")


class TopKEvalRewardCheckpointCallback(TrainerCallback):
    """Keep the best eval checkpoints while preserving the newest one for resume."""

    def __init__(self, metric_name: str, top_k: int):
        self.metric_name = metric_name
        self.top_k = max(top_k, 0)
        self._pending_metrics = {}
        self._records = []

    @staticmethod
    def _checkpoint_step(path: str) -> int:
        match = re.search(r"checkpoint-(\d+)$", path)
        return int(match.group(1)) if match else -1

    @staticmethod
    def _checkpoint_dirs(output_dir: str) -> list[str]:
        if not os.path.isdir(output_dir):
            return []
        return [
            os.path.join(output_dir, name)
            for name in os.listdir(output_dir)
            if re.match(r"checkpoint-\d+$", name) and os.path.isdir(os.path.join(output_dir, name))
        ]

    def _state_path(self, output_dir: str) -> str:
        return os.path.join(output_dir, "topk_eval_rewards.json")

    def _load_records(self, output_dir: str) -> None:
        if self._records:
            return
        state_path = self._state_path(output_dir)
        if os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                self._records = json.load(f)
            return

        for checkpoint_dir in self._checkpoint_dirs(output_dir):
            trainer_state = os.path.join(checkpoint_dir, "trainer_state.json")
            if not os.path.exists(trainer_state):
                continue
            with open(trainer_state, "r", encoding="utf-8") as f:
                log_history = json.load(f).get("log_history", [])
            step = self._checkpoint_step(checkpoint_dir)
            metric = None
            for entry in log_history:
                if entry.get("step", -1) <= step and self.metric_name in entry:
                    metric = entry[self.metric_name]
            if metric is not None:
                self._records.append({"path": checkpoint_dir, "step": step, "metric": float(metric)})

    def _save_records(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        with open(self._state_path(output_dir), "w", encoding="utf-8") as f:
            json.dump(self._records, f, indent=2, sort_keys=True)

    def _ranked_records(self) -> list[dict]:
        existing = {}
        for record in self._records:
            if os.path.isdir(record["path"]):
                existing[record["path"]] = record
        self._records = sorted(
            existing.values(),
            key=lambda record: (record["metric"], record["step"]),
            reverse=True,
        )
        return self._records

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and self.metric_name in metrics:
            self._pending_metrics[state.global_step] = float(metrics[self.metric_name])

    def on_save(self, args, state, control, **kwargs):
        if not getattr(args, "should_save", True) or self.top_k == 0:
            return

        output_dir = args.output_dir
        self._load_records(output_dir)

        checkpoint_dir = os.path.join(output_dir, f"checkpoint-{state.global_step}")
        if state.global_step in self._pending_metrics and os.path.isdir(checkpoint_dir):
            self._records.append(
                {
                    "path": checkpoint_dir,
                    "step": state.global_step,
                    "metric": self._pending_metrics.pop(state.global_step),
                }
            )

        ranked_records = self._ranked_records()
        keep_paths = {record["path"] for record in ranked_records[: self.top_k]}
        latest_checkpoint = find_latest_resumable_checkpoint(output_dir)
        if latest_checkpoint:
            keep_paths.add(latest_checkpoint)

        for checkpoint_dir in self._checkpoint_dirs(output_dir):
            if checkpoint_dir not in keep_paths:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)

        self._records = [record for record in ranked_records if record["path"] in keep_paths]
        self._save_records(output_dir)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train Rank-GRPO with user feedback as verifiable reward.\n\n"
            "This script post-trains an SFT model using offline reinforcement learning (GRPO), "
            "where rank-level rewards are derived from user preference data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    core = parser.add_argument_group("Core setup")
    core.add_argument(
        "--train_path",
        required=True,
        help=(
            "Path to the training dataset directory (load_from_disk). "
            "The training split is loaded from this directory."
        ),
    )
    core.add_argument(
        "--model_name",
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Base model name or path (Hugging Face format).",
    )
    core.add_argument(
        "--sft_checkpoint",
        type=int,
        default=1500,
        help="Checkpoint ID for the supervised fine-tuned (SFT) reference policy.",
    )
    core.add_argument(
        "--reward_func",
        default="exp_inf",
        choices=["exp_inf", "log_decay"],
        help=(
            "Reward shaping function:\n"
            " - exp_inf: per-rank independent exponential/indicator reward.\n"
            " - log_decay: rank-weighted logarithmic decay reward."
        ),
    )
    core.add_argument(
        "--catalog_path",
        default="gt_catalog.pkl",
        help="Path to the ground-truth catalog pickle (used for hit/match validation).",
    )
    core.add_argument(
        "--val_path",
        default=None,
        help="Path to the validation dataset directory.",
    )
    core.add_argument(
        "--val_max_samples",
        type=int,
        default=None,
        help="Maximum number of validation samples.",
    )
    core.add_argument(
        "--no-val_shuffle",
        action="store_true",
        help="Disable shuffling of validation data.",
    )

    opt = parser.add_argument_group("Optimization hyperparameters")
    opt.add_argument("--lr", type=float, default=1e-6, help="Initial learning rate for policy update.")
    opt.add_argument("--adam_beta1", type=float, default=0.9, help="Adam optimizer β₁ parameter.")
    opt.add_argument("--adam_beta2", type=float, default=0.99, help="Adam optimizer β₂ parameter.")
    opt.add_argument("--kl_beta", type=float, default=1e-3, help="KL-divergence penalty coefficient.")
    opt.add_argument("--gradient_accumulation_steps", type=int, default=12, help="Gradient accumulation steps.")
    opt.add_argument("--optim", default="paged_adamw_8bit", help="Optimizer type (paged_adamw_8bit recommended).")

    sched = parser.add_argument_group("Training schedule")
    sched.add_argument("--per_device_train_batch_size", type=int, default=8, help="Training batch size per GPU.")
    sched.add_argument("--per_device_eval_batch_size", type=int, default=8, help="Evaluation batch size per GPU.")
    sched.add_argument("--num_train_epochs", type=int, default=2, help="Number of training epochs.")
    sched.add_argument("--max_steps", type=int, default=-1, help="Stop training after this many optimizer steps.")
    sched.add_argument("--mu", type=int, default=1, help="Number of GRPO iterations (μ=1 = strictly on-policy).")

    gen = parser.add_argument_group("Model / generation parameters")
    gen.add_argument("--max_prompt_length", type=int, default=2048, help="Maximum prompt token length.")
    gen.add_argument("--max_completion_length", type=int, default=1024, help="Maximum generation token length.")
    gen.add_argument("--num_generations", type=int, default=8, help="Number of sampled completions per prompt.")
    gen.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing.")

    vllm = parser.add_argument_group("vLLM inference backend")
    vllm.add_argument("--use_vllm", action="store_true", help="Use vLLM as the inference backend.")
    vllm.add_argument("--vllm_mode", default="colocate", help="vLLM deployment mode: colocate or separate.")
    vllm.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.5,
        help="Fraction of GPU memory allocated to vLLM inference.",
    )

    ### For Qwen2.5-0.5B, please modify this to 2
    vllm.add_argument("--vllm_tensor_parallel_size", type=int, default=4, help="vLLM tensor parallel size.")

    log = parser.add_argument_group("Logging / checkpointing")
    log.add_argument("--wandb_project", default="rank_grpo", help="Weights & Biases project name.")
    log.add_argument("--logging_steps", type=int, default=10, help="Logging frequency in steps.")
    log.add_argument("--save_strategy", default="steps", help="Checkpoint save strategy: steps or epoch.")
    log.add_argument("--save_steps", type=int, default=200, help="Save model every N steps.")
    log.add_argument("--eval_strategy", default="no", help="Evaluation strategy: no, steps, or epoch.")
    log.add_argument("--eval_steps", type=int, default=None, help="Number of steps between evaluations.")
    log.add_argument("--resume", action="store_true", help="Resume training from the latest checkpoint.")
    log.add_argument("--resume_from_checkpoint", default=None, help="Explicit checkpoint directory to resume from.")
    log.add_argument("--topk_checkpoints", type=int, default=3, help="Number of top checkpoints to keep.")
    log.add_argument("--topk_metric", default="eval_reward_total", help="Metric for selecting top checkpoints.")
    log.add_argument("--output_dir", default=None, help="Output directory for checkpoints and logs.")
    log.add_argument(
        "--report_to",
        default=None,
        help="Reporting backend (e.g., tensorboard, wandb).",
    )

    misc = parser.add_argument_group("Miscellaneous")
    misc.add_argument("--seed", type=int, default=3407, help="Random seed for reproducibility.")
    misc.add_argument("--bf16", action="store_true", help="Enable bfloat16 precision.")
    misc.add_argument("--verbose", action="store_true", help="Enable verbose LR scheduler output.")

    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = setup_environment(args.wandb_project)

    # Load datasets and catalog
    gt_catalog = load_catalog(args.catalog_path)
    train_dataset = load_from_disk(os.path.join(args.train_path, "train"))
    val_dataset = None
    if args.val_path and args.eval_strategy != "no":
        val_dataset = load_from_disk(os.path.join(args.val_path, "validation"))
        if args.val_max_samples is not None:
            val_dataset = val_dataset.select(range(min(args.val_max_samples, len(val_dataset))))
    elif args.eval_strategy != "no":
        raise ValueError("--val_path is required when evaluation is enabled.")

    # Reward function selection
    if args.reward_func == "exp_inf":
        reward_func = make_reward_func_individual(rec_num=20, gt_catalog=gt_catalog)
    elif args.reward_func == "log_decay":
        reward_func = make_reward_func(rec_num=20, gt_catalog=gt_catalog)
    else:
        raise ValueError(f"{args.reward_func} not implemented!")

    # Define model paths and W&B run
    if os.path.isabs(args.model_name):
        sft_model_path = os.path.join(args.model_name, f"checkpoint-{args.sft_checkpoint}")
        model_short_name = os.path.basename(args.model_name)
    else:
        sft_model_path = f"./results/{args.model_name}/checkpoint-{args.sft_checkpoint}"
        model_short_name = args.model_name
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"./results/grpo/{model_short_name}_lr{args.lr}_kl{args.kl_beta}_mu{args.mu}"
    run_name = setup_wandb(accelerator, output_dir, model_short_name, args.sft_checkpoint, args.seed, args.wandb_project)

    # ---------------- Learning rate scheduler ----------------
    # According to the paper setup: constant LR for small model, decay for larger models.
    if "0.5B" in args.model_name:
        schedule = [(8000, 1e-6)]  # constant for Qwen2.5-0.5B
    else:
        schedule = [(8000, 1e-7)]  # decay for Llama-3.2-1B/3B
    callbacks = [
        StepLRSchedulerCallback(schedule=schedule, verbose=args.verbose),
        TopKEvalRewardCheckpointCallback(metric_name=args.topk_metric, top_k=args.topk_checkpoints),
    ]

    # ---------------- GRPO Configuration ----------------
    config = GRPOConfig(
        importance_sampling_level="item",
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        beta=args.kl_beta,
        epsilon=0.06,
        epsilon_high=0.08,
        output_dir=output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        num_iterations=args.mu,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        do_eval=val_dataset is not None,
        logging_steps=args.logging_steps,
        report_to=[args.report_to] if args.report_to else ["tensorboard"],
        bf16=args.bf16,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        optim=args.optim,
        lr_scheduler_type="constant",
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        seed=args.seed,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        gradient_checkpointing=args.gradient_checkpointing,
        run_name=run_name,
    )
    config.val_shuffle = not args.no_val_shuffle

    # ---------------- Trainer ----------------
    trainer = ResumableRankGRPOTrainer(
        model=sft_model_path,
        reward_funcs=reward_func,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=callbacks, 
    )

    accelerator.print("🚀 Training …")
    resume_from_checkpoint = None
    if args.resume_from_checkpoint:
        if not is_resumable_checkpoint(args.resume_from_checkpoint):
            raise ValueError(f"Checkpoint is not resumable: {args.resume_from_checkpoint}")
        resume_from_checkpoint = args.resume_from_checkpoint
        accelerator.print(f"Resuming from checkpoint: {resume_from_checkpoint}")
    elif args.resume:
        resume_from_checkpoint = find_latest_resumable_checkpoint(output_dir)
        if resume_from_checkpoint:
            accelerator.print(f"Resuming from latest checkpoint: {resume_from_checkpoint}")
        else:
            accelerator.print("No checkpoint found; starting a fresh run.")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    accelerator.print("✅ Done")


if __name__ == "__main__":
    main()