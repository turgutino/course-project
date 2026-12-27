"""Signal construction: per-task normalisation of the cheap model's answer-side features (ported from lrb_honest2.py zmat)."""
import numpy as np

PROB_FEATS = ["mean_lp", "min_lp", "p05_lp", "frac_p_lt_half", "mean_ent", "mean_margin",
              "tail_mean_lp", "tail_min_lp", "tail_p05_lp", "tail_frac_p_lt_half", "tail_mean_ent", "tail_mean_margin", "truncated"]


def zscore_by_task(cols, tasks, fit_idx, clip=5.0):
    """z-scores every column inside each task, with mean and sd estimated on fit_idx only (no look at held-out rows)."""
    cols = np.asarray(cols, float)
    tasks = np.asarray(tasks)
    fit = np.zeros(len(cols), bool)
    fit[np.asarray(fit_idx)] = True
    Z = np.zeros_like(cols)
    for t in np.unique(tasks):
        m = tasks == t
        ref = cols[fit & m]
        if len(ref) == 0:                      # task absent from the fit part: leave centred at zero
            continue
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -clip, clip)
    return Z
