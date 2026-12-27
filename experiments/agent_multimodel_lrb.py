"""Honest 5-seed multi-model High-Level Decision Model evaluation on real LLMRouterBench (13,596 queries, 14 datasets).

Uses 100% real model outcomes and real billed USD costs from data/llmrouterbench_compact.jsonl
($0 API cost, zero synthetic mock data). Evaluates a heterogeneous 5-model pool:
  - deepseek-v3-0324        (cheap/fast)
  - qwen3-235b-a22b-2507    (strong open-weight mid)
  - deepseek-r1-0528        (open-weight reasoner)
  - gpt-5                   (flagship #1)
  - gemini-2.5-pro          (flagship #2)

Covers all 14 datasets (13,596 queries) PLUS a dedicated Agentic/Hard subset
(tau2: 278, swe-bench: 500, hle: 2,158 = 2,936 queries).

Evaluates:
  1. Static multi-model routing at accuracy loss tolerances 0 / 1 / 2 / 5 pts vs BestSingle (gpt-5 / gemini-2.5-pro)
  2. Episode-level finite-sample plug-in betting guarantee (delta=0.10, fixed-sequence)
  3. Zero-retraining dynamic adaptation under (a) 2.5x price spike on gpt-5 and (b) gpt-5 outage (ban_model)
  4. Policy-aware calibration (raw vs calibrated ECE on selected routes)
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from routerkit.agent.risk_control import certify_episode_policy
from routerkit.agent.uncertainty import PolicyAwareCalibrator

POOL = [
    "deepseek-v3-0324",
    "qwen3-235b-a22b-2507",
    "deepseek-r1-0528",
    "gpt-5",
    "gemini-2.5-pro",
]
AGENTIC_DATASETS = {"tau2", "swe-bench", "hle"}


def load_multimodel_matrix(jsonl_path: str, pool: Sequence[str]):
    """Load exact aligned (N, K) matrices of score, cost, ptok, ctok for queries covered by all K models."""
    pool_idx = {m: i for i, m in enumerate(pool)}
    k = len(pool)
    by_q: Dict[Tuple[str, int], Dict[int, Tuple[float, float, float, float]]] = defaultdict(dict)

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = r["model"]
            if m not in pool_idx:
                continue
            key = (str(r["dataset"]), int(r["index"]))
            by_q[key][pool_idx[m]] = (
                float(r["score"] or 0.0),
                float(r["cost"] or 0.0),
                float(r["ptok"] or 0.0),
                float(r["ctok"] or 0.0),
            )

    keys = sorted(key for key, vals in by_q.items() if len(vals) == k)
    n = len(keys)
    datasets = np.array([key[0] for key in keys], dtype=object)
    scores = np.zeros((n, k), dtype=float)
    costs = np.zeros((n, k), dtype=float)
    ptoks = np.zeros((n, k), dtype=float)
    ctoks = np.zeros((n, k), dtype=float)

    for i, key in enumerate(keys):
        vals = by_q[key]
        for j in range(k):
            scores[i, j], costs[i, j], ptoks[i, j], ctoks[i, j] = vals[j]

    return datasets, scores, costs, ptoks, ctoks


def _build_features(
    datasets: np.ndarray,
    all_ds: List[str],
    log_ptok: np.ndarray,
    log_ctok_cheap: np.ndarray = None,
) -> np.ndarray:
    n = len(datasets)
    ds_to_i = {d: i for i, d in enumerate(all_ds)}
    oh = np.zeros((n, len(all_ds)), dtype=float)
    for i, d in enumerate(datasets):
        if d in ds_to_i:
            oh[i, ds_to_i[d]] = 1.0
    cols = [oh, log_ptok[:, None]]
    if log_ctok_cheap is not None:
        cols.append(log_ctok_cheap[:, None])
    return np.hstack(cols)


def _fit_predict_models(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    c_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-model accuracy (logistic) and log-cost (ridge) predictors on train only."""
    n_te, k = X_te.shape[0], y_tr.shape[1]
    p_hat = np.zeros((n_te, k), dtype=float)
    c_hat = np.zeros((n_te, k), dtype=float)
    for j in range(k):
        yj = (y_tr[:, j] >= 0.5).astype(int)
        if len(np.unique(yj)) < 2:
            p_hat[:, j] = float(np.mean(yj))
        else:
            clf = LogisticRegression(max_iter=400)
            clf.fit(X_tr, yj)
            p_hat[:, j] = clf.predict_proba(X_te)[:, 1]
        reg = Ridge(alpha=1.0)
        reg.fit(X_tr, np.log(np.maximum(c_tr[:, j], 1e-6)))
        c_hat[:, j] = np.exp(reg.predict(X_te))
    return p_hat, c_hat


def _ece_1d(conf: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(conf[m])) - float(np.mean(y[m])))
    return float(ece)


def _select_lambda_policy(
    p_tr: np.ndarray,
    c_tr_pred: np.ndarray,
    y_tr: np.ndarray,
    c_tr_real: np.ndarray,
    ref_acc_tr: float,
    tol: float,
    lam_grid: np.ndarray,
    cascade_cheap_idx: int = -1,
    guaranteed: bool = False,
    ref_y_tr: np.ndarray = None,
    delta: float = 0.10,
    seed: int = 0,
) -> float:
    """Choose cost sensitivity lambda on training fold (honest plain or plug-in betting guaranteed)."""
    # Order lam ascending (0 = safest/cost-unaware -> largest = cheapest)
    if guaranteed:
        assert ref_y_tr is not None
        cands = []
        for lam in lam_grid:
            chosen = np.argmax(p_tr - lam * c_tr_pred, axis=1)
            ys = y_tr[np.arange(len(y_tr)), chosen]
            if cascade_cheap_idx >= 0:
                cs = c_tr_real[:, cascade_cheap_idx] + np.where(
                    chosen == cascade_cheap_idx, 0.0, c_tr_real[np.arange(len(y_tr)), chosen]
                )
            else:
                cs = c_tr_real[np.arange(len(y_tr)), chosen]
            cands.append((f"{lam:.6g}", ys, cs))
        cert = certify_episode_policy(cands, ref_y_tr, tol=tol, delta=delta, order_seed=seed)
        if not cert.certified or cert.selected_index is None:
            return 0.0
        return float(lam_grid[cert.selected_index])

    best_lam = 0.0
    best_cost = float("inf")
    for lam in lam_grid:
        chosen = np.argmax(p_tr - lam * c_tr_pred, axis=1)
        acc = float(np.mean(y_tr[np.arange(len(y_tr)), chosen]))
        if ref_acc_tr - acc <= tol:
            if cascade_cheap_idx >= 0:
                cost = float(
                    np.mean(
                        c_tr_real[:, cascade_cheap_idx]
                        + np.where(chosen == cascade_cheap_idx, 0.0, c_tr_real[np.arange(len(y_tr)), chosen])
                    )
                )
            else:
                cost = float(np.mean(c_tr_real[np.arange(len(y_tr)), chosen]))
            if cost < best_cost:
                best_cost = cost
                best_lam = float(lam)
    return best_lam


def evaluate_subset(
    name: str,
    datasets: np.ndarray,
    scores: np.ndarray,
    costs: np.ndarray,
    ptoks: np.ndarray,
    ctoks: np.ndarray,
    pool: List[str],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> List[str]:
    n, k = scores.shape
    all_ds = sorted(set(datasets.tolist()))
    best_single_idx = int(np.argmax(scores.mean(axis=0)))
    best_single_name = pool[best_single_idx]
    cheap_idx = 0  # deepseek-v3-0324
    mid_idx = 1    # qwen3-235b-a22b-2507

    oracle_acc = float(np.mean(scores.max(axis=1)))
    best_acc = float(np.mean(scores[:, best_single_idx]))
    best_cost = float(np.mean(costs[:, best_single_idx]))

    lines: List[str] = []
    lines.append(f"## Dataset Scope: `{name}` (`N={n}`, `{len(all_ds)}` datasets)")
    lines.append("")
    lines.append("### 1. Individual Model Baselines & Oracle")
    lines.append("")
    lines.append("| Model | Accuracy | Mean Cost ($) | Rel Cost vs BestSingle |")
    lines.append("|---|---:|---:|---:|")
    for j, m in enumerate(pool):
        acc_j = float(np.mean(scores[:, j]))
        cost_j = float(np.mean(costs[:, j]))
        tag = " *(BestSingle)*" if j == best_single_idx else ""
        lines.append(f"| {m}{tag} | {100*acc_j:.2f}% | {cost_j:.5f} | {100*cost_j/best_cost:.1f}% |")
    lines.append(f"| **Oracle (per-query best)** | **{100*oracle_acc:.2f}%** | — | — |")
    lines.append("")

    # Feature matrices (standardized log lengths inside each fold)
    log_ptok = np.log1p(np.maximum(ptoks.mean(axis=1), 0.0))
    log_ctok_mid = np.log1p(np.maximum(ctoks[:, mid_idx], 0.0))

    lam_grid = np.concatenate([[0.0], np.geomspace(0.05, 400.0, 45)])
    tols = [0.01, 0.02, 0.05]

    # Accumulators across 5 seeds x 5 folds
    metrics: Dict[Tuple[str, float], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    cal_raw_eces: List[float] = []
    cal_pol_eces: List[float] = []
    dyn_shift_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    # Stratify by dataset
    ds_int = np.array([all_ds.index(d) for d in datasets], dtype=int)

    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(n), ds_int)):
            # Standardize continuous features using train stats ONLY
            pt_mu, pt_sd = float(log_ptok[tr_idx].mean()), float(log_ptok[tr_idx].std() + 1e-6)
            ct_mu, ct_sd = float(log_ctok_mid[tr_idx].mean()), float(log_ctok_mid[tr_idx].std() + 1e-6)
            lp_tr = (log_ptok[tr_idx] - pt_mu) / pt_sd
            lp_te = (log_ptok[te_idx] - pt_mu) / pt_sd
            lc_tr = (log_ctok_mid[tr_idx] - ct_mu) / ct_sd
            lc_te = (log_ctok_mid[te_idx] - ct_mu) / ct_sd

            X_dir_tr = _build_features(datasets[tr_idx], all_ds, lp_tr)
            X_dir_te = _build_features(datasets[te_idx], all_ds, lp_te)
            X_cas_tr = _build_features(datasets[tr_idx], all_ds, lp_tr, lc_tr)
            X_cas_te = _build_features(datasets[te_idx], all_ds, lp_te, lc_te)

            y_tr, y_te = scores[tr_idx], scores[te_idx]
            c_tr, c_te = costs[tr_idx], costs[te_idx]
            ref_y_tr, ref_y_te = y_tr[:, best_single_idx], y_te[:, best_single_idx]
            ref_acc_tr, ref_acc_te = float(ref_y_tr.mean()), float(ref_y_te.mean())
            ref_cost_te = float(c_te[:, best_single_idx].mean())

            # 1) SkillOrchestra baseline (arXiv:2602.19672): static per-dataset competence & mean cost
            p_so_tr = np.zeros_like(y_tr)
            p_so_te = np.zeros_like(y_te)
            c_so_tr = np.zeros_like(c_tr)
            c_so_te = np.zeros_like(c_te)
            for d in all_ds:
                m_tr = datasets[tr_idx] == d
                m_te = datasets[te_idx] == d
                if np.any(m_tr):
                    p_so_tr[m_tr] = y_tr[m_tr].mean(axis=0)
                    c_so_tr[m_tr] = c_tr[m_tr].mean(axis=0)
                    if np.any(m_te):
                        p_so_te[m_te] = y_tr[m_tr].mean(axis=0)
                        c_so_te[m_te] = c_tr[m_tr].mean(axis=0)

            # 2) DM-Direct (pre-answer decoupled uncertainty + log-cost)
            p_dir_tr, c_dir_tr = _fit_predict_models(X_dir_tr, X_dir_tr, y_tr, c_tr)
            p_dir_te, c_dir_te = _fit_predict_models(X_dir_tr, X_dir_te, y_tr, c_tr)

            # 3) DM-Cascade (mid-tier qwen3-235b runs first; completion length ctok guides escalation across 5 models)
            p_cas_tr, c_cas_tr = _fit_predict_models(X_cas_tr, X_cas_tr, y_tr, c_tr)
            p_cas_te, c_cas_te = _fit_predict_models(X_cas_tr, X_cas_te, y_tr, c_tr)
            # Cascade incremental cost = 0 if keeping mid_idx, else predicted cost of target model
            c_cas_inc_tr = c_cas_tr.copy()
            c_cas_inc_tr[:, mid_idx] = 0.0
            c_cas_inc_te = c_cas_te.copy()
            c_cas_inc_te[:, mid_idx] = 0.0

            # Policy-aware calibration audit on DM-Direct (fit on train selected routes, eval on test)
            if fold_idx == 0:
                sel_tr = np.argmax(p_dir_tr - 5.0 * c_dir_tr, axis=1)
                sel_te = np.argmax(p_dir_te - 5.0 * c_dir_te, axis=1)
                raw_tr = p_dir_tr[np.arange(len(tr_idx)), sel_tr]
                raw_te = p_dir_te[np.arange(len(te_idx)), sel_te]
                out_tr = y_tr[np.arange(len(tr_idx)), sel_tr]
                out_te = y_te[np.arange(len(te_idx)), sel_te]
                routes_tr = [pool[j] for j in sel_tr]
                routes_te = [pool[j] for j in sel_te]
                cal = PolicyAwareCalibrator(min_samples_per_route=20).fit(raw_tr, out_tr, routes_tr)
                cal_te = np.array([cal.predict(float(rv), rt) for rv, rt in zip(raw_te, routes_te)])
                cal_raw_eces.append(_ece_1d(raw_te, out_te))
                cal_pol_eces.append(_ece_1d(cal_te, out_te))

            # Evaluate all policies at each tolerance
            for tol in tols:
                configs = [
                    ("SkillOrchestra", p_so_tr, c_so_tr, p_so_te, c_so_te, -1, False),
                    ("DM-Direct (plain)", p_dir_tr, c_dir_tr, p_dir_te, c_dir_te, -1, False),
                    ("DM-Direct (betting guar)", p_dir_tr, c_dir_tr, p_dir_te, c_dir_te, -1, True),
                    ("DM-Cascade (plain)", p_cas_tr, c_cas_inc_tr, p_cas_te, c_cas_inc_te, mid_idx, False),
                    ("DM-Cascade (betting guar)", p_cas_tr, c_cas_inc_tr, p_cas_te, c_cas_inc_te, mid_idx, True),
                ]
                for label, ptr, ctr, pte, cte, cidx, guar in configs:
                    lam = _select_lambda_policy(
                        ptr, ctr, y_tr, c_tr, ref_acc_tr, tol, lam_grid,
                        cascade_cheap_idx=cidx, guaranteed=guar, ref_y_tr=ref_y_tr,
                        delta=0.10, seed=seed * 100 + fold_idx,
                    )
                    chosen = np.argmax(pte - lam * cte, axis=1)
                    acc_te = float(np.mean(y_te[np.arange(len(te_idx)), chosen]))
                    if cidx >= 0:
                        cost_te = float(
                            np.mean(
                                c_te[:, cidx]
                                + np.where(chosen == cidx, 0.0, c_te[np.arange(len(te_idx)), chosen])
                            )
                        )
                    else:
                        cost_te = float(np.mean(c_te[np.arange(len(te_idx)), chosen]))
                    loss = ref_acc_te - acc_te
                    saving = 100.0 * (1.0 - cost_te / ref_cost_te) if ref_cost_te > 0 else 0.0
                    viol = 1.0 if loss > tol + 1e-9 else 0.0
                    metrics[(label, tol)]["acc"].append(acc_te)
                    metrics[(label, tol)]["loss"].append(loss)
                    metrics[(label, tol)]["saving"].append(saving)
                    metrics[(label, tol)]["viol"].append(viol)

            # Dynamic zero-retraining stress tests at tol=2% (fold 0 per seed)
            if fold_idx == 0:
                gpt5_idx = pool.index("gpt-5")
                lam_so = _select_lambda_policy(p_so_tr, c_so_tr, y_tr, c_tr, ref_acc_tr, 0.02, lam_grid)
                lam_dm = _select_lambda_policy(p_dir_tr, c_dir_tr, y_tr, c_tr, ref_acc_tr, 0.02, lam_grid)

                # (a) Price spike: gpt-5 cost x2.5 at test time
                c_te_spike = c_te.copy()
                c_te_spike[:, gpt5_idx] *= 2.5
                c_dir_te_live = c_dir_te.copy()
                c_dir_te_live[:, gpt5_idx] *= 2.5  # DM-Direct updates explicit cost vector with ZERO retraining

                # Static SkillOrchestra keeps stale cost table -> over-calls spiked gpt-5
                ch_so_stale = np.argmax(p_so_te - lam_so * c_so_te, axis=1)
                ch_dm_adapt = np.argmax(p_dir_te - lam_dm * c_dir_te_live, axis=1)
                ref_spike_cost = float(c_te_spike[:, best_single_idx].mean())
                for nm, ch in (("SkillOrchestra (stale)", ch_so_stale), ("DM-Direct (0-retrain adapt)", ch_dm_adapt)):
                    acc_s = float(np.mean(y_te[np.arange(len(te_idx)), ch]))
                    cost_s = float(np.mean(c_te_spike[np.arange(len(te_idx)), ch]))
                    dyn_shift_metrics[f"cost_spike|{nm}"]["acc"].append(acc_s)
                    dyn_shift_metrics[f"cost_spike|{nm}"]["saving"].append(100.0 * (1.0 - cost_s / ref_spike_cost))

                # (b) Outage (ban_model): gpt-5 becomes unavailable at test time
                avail_mask = np.ones(k, dtype=bool)
                avail_mask[gpt5_idx] = False
                # DM-Direct masks unavailable model immediately (0 retraining)
                scores_dm_ban = p_dir_te - lam_dm * c_dir_te
                scores_dm_ban[:, ~avail_mask] = -1e9
                ch_dm_ban = np.argmax(scores_dm_ban, axis=1)
                acc_ban = float(np.mean(y_te[np.arange(len(te_idx)), ch_dm_ban]))
                cost_ban = float(np.mean(c_te[np.arange(len(te_idx)), ch_dm_ban]))
                dyn_shift_metrics["ban_gpt5|DM-Direct (0-retrain)"]["acc"].append(acc_ban)
                dyn_shift_metrics["ban_gpt5|DM-Direct (0-retrain)"]["saving"].append(100.0 * (1.0 - cost_ban / ref_cost_te))

    lines.append(f"### 2. Five-Seed Honest Held-Out Routing Results (Reference: `{best_single_name}`, acc `{100*best_acc:.2f}%`, cost `${best_cost:.5f}`)")
    lines.append("")
    lines.append("| Policy | 1 pt Saving (Loss / Viol) | 2 pts Saving (Loss / Viol) | 5 pts Saving (Loss / Viol) |")
    lines.append("|---|---|---|---|")
    for label in (
        "SkillOrchestra",
        "DM-Direct (plain)",
        "DM-Direct (betting guar)",
        "DM-Cascade (plain)",
        "DM-Cascade (betting guar)",
    ):
        cells = []
        for tol in tols:
            m = metrics[(label, tol)]
            sav = float(np.mean(m["saving"]))
            los = 100.0 * float(np.mean(m["loss"]))
            vio = 100.0 * float(np.mean(m["viol"]))
            cells.append(f"**{sav:+.1f}%** ({los:+.2f} pp / {vio:.0f}%)")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    lines.append("### 3. Policy-Aware Calibration Audit (Selected Routes, 5-Seed Mean)")
    lines.append(
        f"- Raw selected-route ECE: `{np.mean(cal_raw_eces):.4f}` -> "
        f"Policy-Aware Calibrated ECE (`StartLux-Decision` Sec. 5.5): **`{np.mean(cal_pol_eces):.4f}`**"
    )
    lines.append("")

    lines.append("### 4. Zero-Retraining Dynamic Adaptation Stress Tests (2 pt target, 5-Seed Mean)")
    lines.append("")
    lines.append("| Scenario & Policy | Realized Accuracy | Cost Saved vs BestSingle |")
    lines.append("|---|---:|---:|")
    for key in (
        "cost_spike|SkillOrchestra (stale)",
        "cost_spike|DM-Direct (0-retrain adapt)",
        "ban_gpt5|DM-Direct (0-retrain)",
    ):
        m = dyn_shift_metrics[key]
        lines.append(f"| {key.replace('|', ' — ')} | {100*np.mean(m['acc']):.2f}% | **{np.mean(m['saving']):+.1f}%** |")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="5-model real LLMRouterBench High-Level Decision Model evaluation.")
    parser.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "data", "llmrouterbench_compact.jsonl"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(REPO_ROOT, "runs_agent"))
    args = parser.parse_args()

    datasets, scores, costs, ptoks, ctoks = load_multimodel_matrix(args.data, POOL)

    lines: List[str] = []
    lines.append(f"# Real Multi-Model High-Level Decision Model Evaluation (LLMRouterBench — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    lines.append("")
    lines.append(f"- **Primary source:** `data/llmrouterbench_compact.jsonl` (100% real model outcomes and billed USD costs; `$0` API spend).")
    lines.append(f"- **5-model pool:** `{', '.join(POOL)}`")
    lines.append("- **Protocol:** 5 seeds x 5-fold stratified CV; all predictors, calibrators, and thresholds/lambdas fit strictly on training folds.")
    lines.append("")

    # Scope A: Full 14 datasets (13,596 queries)
    lines.extend(evaluate_subset("ALL_14_DATASETS", datasets, scores, costs, ptoks, ctoks, POOL))

    # Scope B: Agentic / Hard subset (tau2 + swe-bench + hle = 2,936 queries)
    ag_mask = np.array([d in AGENTIC_DATASETS for d in datasets], dtype=bool)
    lines.extend(
        evaluate_subset(
            "AGENTIC_HARD_SUBSET (tau2 + swe-bench + hle)",
            datasets[ag_mask],
            scores[ag_mask],
            costs[ag_mask],
            ptoks[ag_mask],
            ctoks[ag_mask],
            POOL,
        )
    )

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"multimodel_lrb_{ts}.md")
    report = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"SAVED: {out_path}")


if __name__ == "__main__":
    main()
