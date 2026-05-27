"""
Monkey-patch RankGRPOTrainer._compute_loss to log the same dbg/... metrics
as the verl rankgrpo_ppo_loss A/B test instrumentation.

Imported by debug_run_ab.py before train_rank_grpo.main() runs.
Logs JSON lines with prefix DBG_AB| to stderr for the first N steps
(controlled by DBG_LOG_FIRST_N env var, default 200).
"""

import json
import os
import sys
import torch
from torch.utils.tensorboard import SummaryWriter

_N = int(os.environ.get("DBG_LOG_FIRST_N", "200"))
_count = 0
_original_compute_loss = None
_tb_writer = None
_tb_log_dir = None


def _masked_stats(tensor, mask):
    """mean, std, min, max of tensor over mask==True."""
    m = mask.float()
    s = m.sum().clamp(min=1)
    mu = (tensor * m).sum() / s
    var = ((tensor - mu).square() * m).sum() / s
    vals = tensor[mask.bool()]
    return {
        "mean": mu.item(),
        "std": var.sqrt().item(),
        "min": vals.min().item(),
        "max": vals.max().item(),
    }


_drift_checked_at = set()

def _check_param_drift(trainer_self, step):
    """Measure how far the TRL training model has moved from the ref model (SFT checkpoint)."""
    import torch
    global _drift_checked_at
    if step not in {10, 50, 150, 300} or step in _drift_checked_at:
        return
    _drift_checked_at.add(step)

    actor_model = trainer_self.model_wrapped
    ref_model = getattr(trainer_self, "ref_model", None)
    if ref_model is None:
        print(f"[PARAM_DRIFT_TRL] step={step} ref_model is None, cannot measure drift.", flush=True)
        return

    try:
        ref_params = dict(ref_model.named_parameters())
        actor_params = dict(actor_model.named_parameters())
    except Exception as e:
        print(f"[PARAM_DRIFT_TRL] step={step} error: {e}", flush=True)
        return

    total_sq = 0.0
    total_ref_sq = 0.0
    for name in sorted(ref_params.keys()):
        if name not in actor_params:
            continue
        rp = ref_params[name].detach().float()
        ap = actor_params[name].detach().float()
        if rp.shape != ap.shape:
            continue  # ZeRO sharding — param only lives on one rank
        total_sq += (ap - rp).square().sum().item()
        total_ref_sq += rp.square().sum().item()

    drift_l2 = total_sq ** 0.5
    rel_drift = (total_sq / (total_ref_sq + 1e-12)) ** 0.5
    print(f"[PARAM_DRIFT_TRL] step={step} total_drift_l2={drift_l2:.6f} relative_drift={rel_drift:.8f}", flush=True)


def _get_tb_writer(trainer_self):
    """Lazy-init a SummaryWriter in the trainer's tensorboard log directory."""
    global _tb_writer, _tb_log_dir
    if _tb_writer is not None:
        return _tb_writer
    log_dir = getattr(trainer_self.args, "logging_dir", None)
    if log_dir is None:
        log_dir = os.path.join(
            getattr(trainer_self.args, "output_dir", "."),
            "dbg_ab_tb",
        )
    _tb_log_dir = log_dir
    _tb_writer = SummaryWriter(log_dir=log_dir, filename_suffix="_dbg_ab")
    print(f"[dbg_ab] TensorBoard writer created at {log_dir}", flush=True)
    return _tb_writer


def _log_to_tb(trainer_self, step, metrics: dict):
    """Write a flat dict of scalars to TensorBoard (main process only)."""
    if not trainer_self.accelerator.is_main_process:
        return
    writer = _get_tb_writer(trainer_self)
    for key, value in metrics.items():
        writer.add_scalar(f"dbg_trl/{key}", value, global_step=step)


def _patched_compute_loss(trainer_self, model, inputs):
    global _count, _original_compute_loss

    loss = _original_compute_loss(trainer_self, model, inputs)

    # Measure parameter drift from SFT at milestones
    step = int(trainer_self.state.global_step)
    _check_param_drift(trainer_self, step)

    # ---- TensorBoard: log lightweight metrics every step ----
    try:
        mask_for_loss = inputs.get("item_token_mask", inputs.get("completion_mask"))
        if mask_for_loss is not None:
            mbool = mask_for_loss.bool()
            adv = inputs["advantages"]
            adv_stats = _masked_stats(adv, mbool)
            loss_val = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
            tb_metrics = {
                "adv_mean": adv_stats["mean"],
                "adv_std": adv_stats["std"],
                "adv_min": adv_stats["min"],
                "adv_max": adv_stats["max"],
                "loss": loss_val,
                "mask_tokens": int(mask_for_loss.float().sum().item()),
            }
            _log_to_tb(trainer_self, step, tb_metrics)
    except Exception:
        pass  # never fail training for metrics

    # ---- stderr JSON: full diagnostics for first N steps only ----
    if _count >= _N:
        _count += 1
        return loss

    with torch.no_grad():
        mask_for_loss = inputs.get("item_token_mask", inputs.get("completion_mask"))
        if mask_for_loss is None:
            _count += 1
            return loss
        mbool = mask_for_loss.bool()
        mfloat = mask_for_loss.float()
        msum = mfloat.sum().clamp(min=1)

        adv = inputs["advantages"]
        old_lp = inputs.get("old_per_token_logps")
        ref_lp = inputs.get("ref_per_token_logps")

        # Recompute current per_token_logps (costly but only for first N steps)
        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_mask = inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attn_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        per_token_logps, _ = trainer_self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attn_mask,
            logits_to_keep=completion_ids.size(1),
            compute_entropy=False,
        )

        # If old_lp is None (aligned steps), use detached current logps
        if old_lp is None:
            old_lp_effective = per_token_logps.detach()
        else:
            old_lp_effective = old_lp

        step_info = {
            "step": int(trainer_self.state.global_step),
            "dbg/adv": _masked_stats(adv, mbool),
            "dbg/logp_actor_mean": (per_token_logps * mfloat).sum().item() / msum.item(),
            "dbg/logp_old_mean": (old_lp_effective * mfloat).sum().item() / msum.item(),
        }
        if ref_lp is not None:
            step_info["dbg/logp_ref_mean"] = (ref_lp * mfloat).sum().item() / msum.item()

        # PG loss: approximate per-token stats (same formula as _compute_loss)
        epsilon_low = getattr(trainer_self, "epsilon_low", 0.2)
        epsilon_high = getattr(trainer_self, "epsilon_high", 0.2)
        log_ratio = per_token_logps - old_lp_effective
        importance_level = getattr(trainer_self, "importance_sampling_level", "item")
        if importance_level == "item":
            seg_ids = inputs.get("item_seg_ids")
            rec_num = getattr(trainer_self, "rec_num", 20)
            if seg_ids is not None and rec_num is not None:
                seg_clamped = seg_ids.clamp(min=0, max=rec_num).long()
                mfl = mask_for_loss.to(log_ratio.dtype)
                B, T = seg_ids.size()
                Imax = rec_num + 1
                sums = torch.zeros((B, Imax), dtype=log_ratio.dtype, device=log_ratio.device)
                cnts = torch.zeros((B, Imax), dtype=log_ratio.dtype, device=log_ratio.device)
                sums.scatter_add_(1, seg_clamped, log_ratio * mfl)
                cnts.scatter_add_(1, seg_clamped, mfl)
                means = sums / cnts.clamp(min=1)
                log_importance = means.gather(1, seg_clamped)
            else:
                log_importance = log_ratio
        else:
            log_importance = log_ratio

        coef1 = torch.exp(log_importance)
        coef2 = torch.clamp(coef1, 1 - epsilon_low, 1 + epsilon_high)
        adv_2d = adv.unsqueeze(1) if adv.ndim == 1 else adv
        pg_tok = -torch.min(coef1 * adv_2d, coef2 * adv_2d)

        if getattr(trainer_self, "beta", 0.0) != 0 and ref_lp is not None:
            kl_tok = torch.exp(ref_lp - per_token_logps) - (ref_lp - per_token_logps) - 1
            step_info["dbg/kl_tok"] = _masked_stats(kl_tok, mbool)

        step_info["dbg/pg_tok"] = _masked_stats(pg_tok, mbool)
        step_info["dbg/pg_loss_agg"] = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
        step_info["dbg/final_loss"] = loss.item() if isinstance(loss, torch.Tensor) else float(loss)

        # Include mask info for sanity
        step_info["dbg/mask_tokens"] = int(msum.item())

        # Also push the full stderr diagnostics to TensorBoard
        try:
            tb_full = {}
            for k, v in step_info.items():
                if k == "step":
                    continue
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        tb_full[f"{k.strip('dbg/')}_{sk}"] = sv
                else:
                    tb_full[k.strip("dbg/")] = v
            _log_to_tb(trainer_self, step, tb_full)
        except Exception:
            pass

        print(f"DBG_AB|{json.dumps(step_info)}", file=sys.stderr, flush=True)
        _count += 1

    return loss


def install():
    global _original_compute_loss
    from rank_grpo_trainer import RankGRPOTrainer
    if _original_compute_loss is not None:
        return
    _original_compute_loss = RankGRPOTrainer._compute_loss
    RankGRPOTrainer._compute_loss = _patched_compute_loss
    print("[dbg_ab] patched RankGRPOTrainer._compute_loss", flush=True)


install()
