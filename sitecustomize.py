"""Auto-import debug_ab_metrics if DBG_LOG_FIRST_N is set."""
import os
if os.environ.get("DBG_LOG_FIRST_N"):
    import debug_ab_metrics
