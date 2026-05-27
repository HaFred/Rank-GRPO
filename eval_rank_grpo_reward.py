import argparse
import json
import os
import re
import shutil

import numpy as np
from datasets import load_from_disk
from torch.utils.tensorboard import SummaryWriter
from transformers import PreTrainedTokenizerBase
from tqdm import tqdm
from vllm import LLM, SamplingParams

from libs.data import load_catalog
from libs.reward_funcs import make_reward_func, make_reward_func_individual

if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
    PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: self.all_special_tokens)


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Rank-GRPO checkpoint reward evaluation.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory to evaluate.")
    parser.add_argument("--output_dir", required=True, help="Training output directory.")
    parser.add_argument("--val_path", required=True, help="Validation dataset root containing validation split.")
    parser.add_argument("--catalog_path", required=True, help="Ground-truth catalog pickle path.")
    parser.add_argument("--reward_func", default="exp_inf", choices=["exp_inf", "log_decay"])
    parser.add_argument("--val_max_samples", type=int, default=1600)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--max_completion_length", type=int, default=1024)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.25)
    parser.add_argument("--topk_checkpoints", type=int, default=3)
    parser.add_argument("--topk_metric", default="eval_reward_total")
    return parser.parse_args()


def checkpoint_step(checkpoint_dir: str) -> int:
    match = re.search(r"checkpoint-(\d+)$", checkpoint_dir)
    if not match:
        raise ValueError(f"Cannot parse checkpoint step from {checkpoint_dir}")
    return int(match.group(1))


def is_resumable_checkpoint(checkpoint_dir: str) -> bool:
    latest_path = os.path.join(checkpoint_dir, "latest")
    if not os.path.isfile(latest_path):
        return False
    with open(latest_path, "r", encoding="utf-8") as f:
        tag = f.read().strip()
    return bool(tag) and os.path.isdir(os.path.join(checkpoint_dir, tag))


def checkpoint_dirs(output_dir: str) -> list[str]:
    if not os.path.isdir(output_dir):
        return []
    return [
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if re.fullmatch(r"checkpoint-\d+", name) and os.path.isdir(os.path.join(output_dir, name))
    ]


def latest_resumable_checkpoint(output_dir: str) -> str | None:
    candidates = [(checkpoint_step(path), path) for path in checkpoint_dirs(output_dir) if is_resumable_checkpoint(path)]
    return max(candidates, default=(None, None))[1]


def load_topk_records(output_dir: str) -> list[dict]:
    path = os.path.join(output_dir, "topk_eval_rewards.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_topk_records(output_dir: str, records: list[dict]) -> None:
    path = os.path.join(output_dir, "topk_eval_rewards.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, sort_keys=True)


def update_topk(output_dir: str, checkpoint: str, metric: float, top_k: int) -> None:
    step = checkpoint_step(checkpoint)
    records = [record for record in load_topk_records(output_dir) if os.path.isdir(record["path"])]
    records = [record for record in records if os.path.abspath(record["path"]) != os.path.abspath(checkpoint)]
    records.append({"path": checkpoint, "step": step, "metric": float(metric)})
    records = sorted(records, key=lambda record: (record["metric"], record["step"]), reverse=True)

    keep_paths = {record["path"] for record in records[:top_k]}
    latest_checkpoint = latest_resumable_checkpoint(output_dir)
    if latest_checkpoint:
        keep_paths.add(latest_checkpoint)

    for path in checkpoint_dirs(output_dir):
        if path not in keep_paths:
            shutil.rmtree(path, ignore_errors=True)

    save_topk_records(output_dir, [record for record in records if record["path"] in keep_paths])


def append_trainer_state_eval(checkpoint: str, metric_name: str, metric: float) -> None:
    path = os.path.join(checkpoint, "trainer_state.json")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        state = json.load(f)
    step = checkpoint_step(checkpoint)
    state.setdefault("log_history", []).append({"step": step, metric_name: float(metric)})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def main():
    args = parse_args()
    step = checkpoint_step(args.checkpoint)

    val_dataset = load_from_disk(os.path.join(args.val_path, "validation"))
    if args.val_max_samples is not None:
        val_dataset = val_dataset.select(range(min(args.val_max_samples, len(val_dataset))))

    catalog = load_catalog(args.catalog_path)
    if args.reward_func == "exp_inf":
        reward_func = make_reward_func_individual(rec_num=20, gt_catalog=catalog)
    else:
        reward_func = make_reward_func(rec_num=20, gt_catalog=catalog)

    llm = LLM(
        model=args.checkpoint,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=3072,
    )
    sampling_params = SamplingParams(
        n=args.num_generations,
        repetition_penalty=1.0,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=args.max_completion_length,
    )

    prompts = [item["prompt"] for item in val_dataset]
    outputs = llm.chat(prompts, sampling_params=sampling_params, use_tqdm=True)

    completions = []
    groundtruth = []
    seen_titles = []
    for item, output in tqdm(list(zip(val_dataset, outputs)), desc="Scoring rewards"):
        for completion in output.outputs:
            completions.append([{"role": "assistant", "content": completion.text}])
            groundtruth.append(item["groundtruth_with_release_year"])
            seen_titles.append(item["seen_titles"])

    rewards = np.asarray(
        reward_func(completions=completions, groundtruth_with_release_year=groundtruth, seen_titles=seen_titles),
        dtype=np.float64,
    )
    reward_total = float(rewards.sum(axis=1).mean()) if len(rewards) else 0.0

    tb_dir = os.path.join(args.output_dir, "runs", "external_eval")
    writer = SummaryWriter(log_dir=tb_dir)
    writer.add_scalar("eval/reward_total", reward_total, step)
    writer.add_scalar("eval_reward_total", reward_total, step)
    writer.flush()
    writer.close()

    append_trainer_state_eval(args.checkpoint, args.topk_metric, reward_total)
    update_topk(args.output_dir, args.checkpoint, reward_total, args.topk_checkpoints)
    print(f"eval_reward_total step={step}: {reward_total:.6f}")


if __name__ == "__main__":
    main()
