#!/usr/bin/env python3
"""Wrapper that imports debug_ab_metrics and then runs train_rank_grpo.main()."""
import os, sys

_BASE = os.path.dirname(os.path.abspath(__file__))

# rank_grpo_trainer lives in libs/trl — must be on sys.path before the debug
# module tries to import it
sys.path.insert(0, os.path.join(_BASE, "libs", "trl"))
sys.path.insert(0, _BASE)

# Set DBG_LOG_FIRST_N if not already set
os.environ.setdefault("DBG_LOG_FIRST_N", "200")

import debug_ab_metrics  # monkey-patches RankGRPOTrainer._compute_loss

# Now run the original training entry point
import train_rank_grpo
train_rank_grpo.main()
