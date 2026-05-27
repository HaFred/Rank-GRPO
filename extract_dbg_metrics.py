#!/usr/bin/env python3
"""Extract DBG_AB| JSON lines from a TRL debug log and dump as table / CSV.

Usage:
  python extract_dbg_metrics.py logs/trl_debug_ab_gpus2_3.log
  python extract_dbg_metrics.py logs/trl_debug_ab_gpus2_3.log --csv > metrics.csv
  python extract_dbg_metrics.py logs/trl_debug_ab_gpus2_3.log --tail 20
"""
import json
import re
import sys


def parse_log(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("DBG_AB|"):
                try:
                    rows.append(json.loads(line[len("DBG_AB|"):]))
                except json.JSONDecodeError:
                    continue
    return rows


def _val(d, key, subkey="mean"):
    """Extract a scalar from a {mean, std, min, max} dict or plain value."""
    v = d.get(key)
    if isinstance(v, dict):
        return v.get(subkey, v)
    return v


def main():
    args = sys.argv[1:]
    csv_mode = "--csv" in args
    tail_n = None

    for i, a in enumerate(args):
        if a.startswith("--tail="):
            tail_n = int(a.split("=", 1)[1])
        elif a == "--tail":
            tail_n = int(args[i + 1])

    paths = [a for a in args if not a.startswith("--") and a != "csv" and a != "--csv"
             and a != "--tail"]
    # Remove the tail value if it was a separate arg
    paths = [p for p in paths if not re.match(r"^\d+$", p)]

    if not paths:
        # try to find recent debug log
        import glob
        candidates = sorted(glob.glob("logs/trl_debug_ab_*.log"), key=lambda p: p, reverse=True)
        if candidates:
            paths = [candidates[0]]
            print(f"Auto-selected: {paths[0]}", file=sys.stderr)
        else:
            print("Usage: extract_dbg_metrics.py <logfile> [--csv] [--tail N]", file=sys.stderr)
            sys.exit(1)

    rows = parse_log(paths[0])
    if tail_n:
        rows = rows[-tail_n:]

    if not rows:
        print("No DBG_AB| lines found.", file=sys.stderr)
        sys.exit(1)

    # ---- determine which keys exist ----
    keys = [
        ("step", "step", None),
        ("adv_mean", "dbg/adv", "mean"),
        ("adv_std", "dbg/adv", "std"),
        ("adv_min", "dbg/adv", "min"),
        ("adv_max", "dbg/adv", "max"),
        ("logp_actor", "dbg/logp_actor_mean", None),
        ("logp_old", "dbg/logp_old_mean", None),
        ("logp_ref", "dbg/logp_ref_mean", None),
        ("kl_mean", "dbg/kl_tok", "mean"),
        ("kl_std", "dbg/kl_tok", "std"),
        ("pg_tok_mean", "dbg/pg_tok", "mean"),
        ("pg_tok_std", "dbg/pg_tok", "std"),
        ("pg_loss_agg", "dbg/pg_loss_agg", None),
        ("final_loss", "dbg/final_loss", None),
        ("mask_tokens", "dbg/mask_tokens", None),
    ]

    if csv_mode:
        headers = [k[0] for k in keys if k[1] in rows[0] or any(
            isinstance(rows[0].get(k[1]), dict) and k[2] in rows[0].get(k[1], {})
            for k2 in [k]
        )]
        # filter to actually present
        present = []
        for k in keys:
            v = rows[0].get(k[1])
            if v is None:
                continue
            if isinstance(v, dict) and k[2] is not None and k[2] not in v:
                continue
            present.append(k[0])

        print(",".join(present))
        for r in rows:
            vals = []
            for k in keys:
                if k[0] not in present:
                    continue
                if k[0] == "step":
                    vals.append(str(r.get("step", "")))
                elif k[2] is None:
                    vals.append(str(r.get(k[1], "")))
                else:
                    d = r.get(k[1], {})
                    vals.append(str(d.get(k[2], "")) if isinstance(d, dict) else str(d))
            print(",".join(vals))
    else:
        for r in rows:
            step = r.get("step", "?")
            adv = _val(r, "dbg/adv", "mean")
            adv_s = _val(r, "dbg/adv", "std")
            pg_m = _val(r, "dbg/pg_tok", "mean")
            pg_s = _val(r, "dbg/pg_tok", "std")
            kl_m = _val(r, "dbg/kl_tok", "mean")
            lp_a = r.get("dbg/logp_actor_mean", "?")
            lp_o = r.get("dbg/logp_old_mean", "?")
            f_loss = r.get("dbg/final_loss", "?")
            n_tok = r.get("dbg/mask_tokens", "?")

            print(
                f"step={step:4d}  adv={adv:9.6f}±{adv_s:.6f}  "
                f"pg_tok={pg_m:9.6f}±{pg_s:.6f}  "
                f"kl={kl_m:9.6f}  "
                f"logp_a={lp_a:8.4f}  logp_o={lp_o:8.4f}  "
                f"loss={f_loss:9.6f}  mask_tok={n_tok}"
            )


if __name__ == "__main__":
    main()
