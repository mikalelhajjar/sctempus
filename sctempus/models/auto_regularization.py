"""
Auto-scaling for scTempus training.

Automatically adapts architecture, regularization, and training parameters
based on dataset characteristics.  Three scaling axes:

1. **Architecture** — hidden_dims, head_dims, n_hvg scale with dataset size
2. **Regularization** — dropout, weight_decay, patience, LR, augmentation
3. **Training mode** — Full vs Focused vs Abort based on cell type quality

Also assesses cell type transcriptomic diversity to decide whether the
hierarchical (per-CT heads) or flat (single shared head) mode is appropriate.
"""

import copy
import numpy as np
import pandas as pd
from scipy import sparse


# ---------------------------------------------------------------------------
# Anchor points for smooth interpolation
# ---------------------------------------------------------------------------
# [small, medium, large] dataset sizes
_CELL_ANCHORS = [5_000, 12_500, 20_000]

_PARAM_TABLE = {
    # parameter_name:      [small, medium, large]
    "dropout_encoder":     [0.40,  0.30,  0.20],
    "dropout_head":        [0.30,  0.20,  0.15],
    "weight_decay":        [5e-4,  1e-4,  5e-5],
    "patience_stage1":     [7,     10,    15],
    "patience_stage2":     [3,     5,     7],
    "stage2_epochs":       [10,    15,    20],
    "grad_clip":           [1.0,   1.0,   1.0],
    "scheduler_patience":  [3,     5,     7],
    "lr_stage1":           [5e-4,  1e-3,  1e-3],
    "lr_stage2":           [5e-5,  1e-4,  1e-4],
}

_AUG_TABLE = {
    # parameter:          [small, medium, large]
    "input_noise_std":    [0.08,  0.05,  0.05],
    "age_jitter_std":     [1.5,   1.0,   1.0],
    "mixup_prob":         [0.4,   0.3,   0.3],
    "mixup_alpha":        [0.5,   0.4,   0.4],
}


def _interp(n_cells, values):
    """Smooth interpolation across cell-count anchors."""
    return float(np.interp(n_cells, _CELL_ANCHORS, values))


def compute_adaptive_params(adata, config,
                            cell_type_col='cell_type',
                            age_col='age_months'):
    """Compute dataset-adaptive training parameters.

    Measures dataset characteristics and adapts regularization via smooth
    interpolation.  Architecture (hidden_dims, head_dims, n_hvg) is never
    modified — it stays at config defaults for all dataset sizes.

    Parameters
    ----------
    adata : AnnData
        The training dataset (after preprocessing / filtering).
    config : dict
        Original config loaded from YAML.  A **deep copy** is made; the
        original is never mutated.
    cell_type_col, age_col : str
        Column names in ``adata.obs``.

    Returns
    -------
    adapted : dict
        Deep copy of *config* with ``config['model']`` and
        ``config['training']`` values adjusted.
    """
    adapted = copy.deepcopy(config)

    # ── Step 1: Measure dataset stats ─────────────────────────────────────
    obs = adata.obs
    n_cells = adata.n_obs
    n_ages = int(obs[age_col].nunique())
    ct_counts = obs[cell_type_col].value_counts()
    n_cell_types = len(ct_counts)
    min_cells_per_type = int(ct_counts.min()) if len(ct_counts) > 0 else 0
    median_cells_per_type = int(ct_counts.median()) if len(ct_counts) > 0 else 0

    # ── Step 2: Regularization scaling (smooth interpolation) ───────────
    reg_changes = []  # (param, base_val, new_val, reason)

    for param, anchors in _PARAM_TABLE.items():
        new_val = _interp(n_cells, anchors)

        if param in ("dropout_encoder", "dropout_head"):
            base_val = config['model'].get(param, anchors[1])
            adapted['model'][param] = round(new_val, 3)
        else:
            base_val = config['training'].get(param, anchors[1])
            if "patience" in param or "epochs" in param:
                new_val = int(round(new_val))
                adapted['training'][param] = new_val
            else:
                adapted['training'][param] = round(new_val, 6)

        reg_changes.append((param, base_val,
                            adapted['model'].get(param, adapted['training'].get(param, new_val)),
                            "interpolated"))

    # --- Secondary adjustments for few ages ---
    if n_ages < 5:
        bump = 0.05
        adapted['model']['dropout_encoder'] = round(
            adapted['model']['dropout_encoder'] + bump, 3)
        adapted['model']['dropout_head'] = round(
            adapted['model']['dropout_head'] + bump, 3)
        adapted['training']['patience_stage1'] = max(
            3, adapted['training']['patience_stage1'] - 2)
        adapted['training']['patience_stage2'] = max(
            2, adapted['training']['patience_stage2'] - 2)
        reg_changes.append(("(few ages adj)", n_ages, f"+{bump} dropout, -2 patience",
                            f"only {n_ages} ages"))

    # --- Secondary adjustment for tiny cell types ---
    if min_cells_per_type < 50:
        bump = 0.05
        adapted['model']['dropout_head'] = round(
            adapted['model']['dropout_head'] + bump, 3)
        reg_changes.append(("(tiny CT adj)", min_cells_per_type,
                            f"+{bump} head dropout",
                            f"min CT has {min_cells_per_type} cells"))

    # --- Augmentation ---
    aug = adapted['training'].setdefault('augmentation', {})
    if n_cells < 5_000:
        adapted['training']['use_augmentation'] = True
        for param, anchors in _AUG_TABLE.items():
            base_val = config['training'].get('augmentation', {}).get(param, anchors[1])
            new_val = _interp(n_cells, anchors)
            aug[param] = round(new_val, 3)
            reg_changes.append((f"aug.{param}", base_val, aug[param], "small dataset"))
    elif n_cells < 20_000:
        for param, anchors in _AUG_TABLE.items():
            new_val = _interp(n_cells, anchors)
            aug[param] = round(new_val, 3)

    # ── Determine regime label ────────────────────────────────────────────
    if n_cells < 5_000:
        regime = "SMALL (<5K cells)"
    elif n_cells < 20_000:
        regime = "MEDIUM (5K–20K cells)"
    else:
        regime = "LARGE (>20K cells)"

    # ── Step 3: Print summary ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Adaptive Regularization Scaling")
    print("=" * 60)
    print(f"  Dataset: {n_cells:,} cells | {n_ages} ages | "
          f"{n_cell_types} cell types | "
          f"min {min_cells_per_type} cells/type | "
          f"median {median_cells_per_type} cells/type")
    print(f"  Regime: {regime}")
    print()
    print(f"    {'Parameter':<25} {'Base':>10} {'Adapted':>10}  Reason")
    print(f"    {'-'*25} {'-'*10} {'-'*10}  {'-'*20}")

    for param, base, new, reason in reg_changes:
        if param.startswith("("):
            print(f"    {param:<25} {str(base):>10} {str(new):>10}  {reason}")
        else:
            base_s = _format_val(base)
            new_s = _format_val(new)
            marker = " *" if str(base_s) != str(new_s) else ""
            print(f"    {param:<25} {base_s:>10} {new_s:>10}  {reason}{marker}")

    print("=" * 60)

    return adapted


def _format_val(v):
    """Format a value for the summary table."""
    if isinstance(v, float):
        if v < 0.001:
            return f"{v:.1e}"
        return f"{v:.4f}"
    return str(v)


# ---------------------------------------------------------------------------
# Pre-training cell type quality assessment — Full vs Focused mode
# ---------------------------------------------------------------------------

def assess_cell_type_quality(adata, config=None,
                             cell_type_col='cell_type',
                             age_col='age_months',
                             min_cells=100,
                             min_ages=4,
                             min_cells_per_age=10,
                             pass_rate_threshold=0.70):
    """Assess each cell type's data quality and decide Full vs Focused mode.

    For each cell type, checks:
    - Total cell count >= *min_cells*
    - Number of distinct ages with >= *min_cells_per_age* cells >= *min_ages*

    Mode decision:
    - 70%+ pass → Full mode (train on all cell types)
    - <70% pass but >=2 pass → Focused mode (train on passing types only)
    - <2 pass → Abort

    Parameters
    ----------
    adata : AnnData
        Dataset after preprocessing / include_in_analysis filtering.
    config : dict or None
        Pipeline config (unused currently, reserved for overrides).
    cell_type_col, age_col : str
        Column names in ``adata.obs``.
    min_cells, min_ages, min_cells_per_age : int
        Quality thresholds.
    pass_rate_threshold : float
        Fraction of cell types that must pass for Full mode.

    Returns
    -------
    dict with keys:
        mode : 'full' | 'focused' | 'abort'
        included_types : list[str]
        excluded_types : dict[str, str]  (ct → reason)
        per_type : list[dict]  (ct, n_cells, n_qualifying_ages, total_ages, passed)
        pass_rate : float
        reason : str
    """
    obs = adata.obs
    all_ages = sorted(obs[age_col].dropna().unique())
    n_total_ages = len(all_ages)
    cell_types = sorted(obs[cell_type_col].unique())

    per_type = []
    included = []
    excluded = {}

    for ct in cell_types:
        ct_obs = obs[obs[cell_type_col] == ct]
        n_cells = len(ct_obs)

        # Count ages with at least min_cells_per_age cells
        age_counts = ct_obs[age_col].value_counts()
        qualifying_ages = int((age_counts >= min_cells_per_age).sum())

        passed = n_cells >= min_cells and qualifying_ages >= min_ages

        reasons = []
        if n_cells < min_cells:
            reasons.append(f"{n_cells} cells < {min_cells}")
        if qualifying_ages < min_ages:
            reasons.append(f"{qualifying_ages} ages < {min_ages}")

        per_type.append({
            'cell_type': ct,
            'n_cells': n_cells,
            'n_qualifying_ages': qualifying_ages,
            'total_ages': n_total_ages,
            'passed': passed,
        })

        if passed:
            included.append(ct)
        else:
            excluded[ct] = ', '.join(reasons) if reasons else 'unknown'

    n_passed = len(included)
    n_total = len(cell_types)
    pass_rate = n_passed / max(n_total, 1)

    if pass_rate >= pass_rate_threshold:
        mode = 'full'
        reason = f"{pass_rate:.0%} of cell types passed (≥{pass_rate_threshold:.0%} threshold)"
    elif n_passed >= 2:
        mode = 'focused'
        reason = f"{pass_rate:.0%} of cell types passed (below {pass_rate_threshold:.0%} threshold)"
    else:
        mode = 'abort'
        reason = f"Only {n_passed} cell type(s) passed — fewer than 2 required"

    # Print assessment
    print("\n" + "=" * 60)
    print("Pre-Training Cell Type Quality Assessment")
    print("=" * 60)
    print(f"  Thresholds: ≥{min_cells} cells AND ≥{min_ages} ages with {min_cells_per_age}+ cells")
    print()
    print(f"  {'Cell Type':<25s} {'Cells':>7s}   {'Ages ('+str(min_cells_per_age)+'+)':>10s}   Status")
    print(f"  {'-'*25} {'-'*7}   {'-'*10}   {'-'*25}")

    for info in per_type:
        ct = info['cell_type']
        n = info['n_cells']
        qa = info['n_qualifying_ages']
        ta = info['total_ages']
        if info['passed']:
            status = "PASS"
        else:
            status = f"FAIL ({excluded[ct]})"
        print(f"  {ct:<25s} {n:>7,d}   {qa:>3d}/{ta:<6d}   {status}")

    mode_label = mode.upper() + " MODE" if mode != 'abort' else "ABORT"
    print(f"\n  Passed: {n_passed}/{n_total} ({pass_rate:.0%}) → {mode_label}")

    if mode == 'focused':
        print(f"  Training will use only {n_passed} passing cell types.")
        print(f"  Excluded: {list(excluded.keys())}")
    elif mode == 'abort':
        print(f"\n  Insufficient data quality. Fewer than 2 cell types have adequate")
        print(f"  age coverage for training. Consider merging additional datasets or")
        print(f"  using a simpler analysis approach.")

    print("=" * 60)

    return {
        'mode': mode,
        'included_types': included,
        'excluded_types': excluded,
        'per_type': per_type,
        'pass_rate': round(pass_rate, 3),
        'reason': reason,
        'threshold_min_cells': min_cells,
        'threshold_min_ages': min_ages,
    }


# ---------------------------------------------------------------------------
# Cell type transcriptomic diversity assessment
# ---------------------------------------------------------------------------

def assess_ct_diversity(adata, cell_type_col='cell_type',
                        correlation_threshold=0.85):
    """Check whether cell types are transcriptomically diverse enough for
    hierarchical (per-CT head) training.

    Computes the mean expression profile per cell type using the expression
    matrix in ``adata.X``, then measures pairwise Pearson correlations between
    all cell type centroids.  If the average pairwise correlation exceeds
    *correlation_threshold*, the cell types are too similar for per-CT heads
    to add value, and flat mode (shared encoder + single head) is recommended.

    Parameters
    ----------
    adata : AnnData
        Dataset with expression matrix and ``cell_type_col`` in ``.obs``.
    cell_type_col : str
        Column in ``adata.obs`` with cell type labels.
    correlation_threshold : float
        Mean pairwise correlation above which flat mode is triggered.

    Returns
    -------
    dict
        ``use_flat_mode`` : bool
        ``mean_pairwise_corr`` : float
        ``n_cell_types`` : int
        ``corr_matrix`` : pd.DataFrame (CT × CT correlations)
    """
    cell_types = sorted(adata.obs[cell_type_col].unique())
    n_ct = len(cell_types)

    if n_ct < 2:
        return {
            'use_flat_mode': True,
            'mean_pairwise_corr': 1.0,
            'n_cell_types': n_ct,
            'corr_matrix': pd.DataFrame(),
        }

    # Compute per-CT mean expression (dense)
    X = adata.X
    centroids = []
    for ct in cell_types:
        mask = (adata.obs[cell_type_col] == ct).values
        ct_X = X[mask]
        if sparse.issparse(ct_X):
            ct_X = ct_X.toarray()
        centroids.append(np.asarray(ct_X, dtype=np.float64).mean(axis=0))

    centroid_mat = np.vstack(centroids)  # (n_ct, n_genes)

    # Pairwise Pearson correlation
    corr = np.corrcoef(centroid_mat)  # (n_ct, n_ct)
    corr_df = pd.DataFrame(corr, index=cell_types, columns=cell_types)

    # Mean of upper triangle (excluding diagonal)
    mask_upper = np.triu(np.ones_like(corr, dtype=bool), k=1)
    mean_corr = float(corr[mask_upper].mean())

    use_flat = mean_corr > correlation_threshold

    # Print summary
    print("\n" + "=" * 60)
    print("Cell Type Transcriptomic Diversity Check")
    print("=" * 60)
    print(f"  Cell types: {n_ct}")
    print(f"  Mean pairwise centroid correlation: {mean_corr:.4f}")
    print(f"  Threshold for flat mode: {correlation_threshold:.2f}")

    if use_flat:
        print(f"\n  NOTE: Cell types in this tissue are transcriptomically similar "
              f"(mean pairwise correlation: {mean_corr:.2f}).")
        print(f"  The hierarchical cell-type-specific heads may not add value.")
        print(f"  Running in FLAT MODE (shared encoder only, single output head).")
    else:
        print(f"\n  Diversity is sufficient for hierarchical (per-CT head) training.")

    print("=" * 60)

    return {
        'use_flat_mode': use_flat,
        'mean_pairwise_corr': mean_corr,
        'n_cell_types': n_ct,
        'corr_matrix': corr_df,
    }


# ---------------------------------------------------------------------------
# Cell type R² tier classification
# ---------------------------------------------------------------------------

_TIER_FULL = 'full'        # R² > 0.3
_TIER_PARTIAL = 'partial'  # 0.1 <= R² <= 0.3
_TIER_SKIP = 'skip'        # R² < 0.1


def classify_ct_tiers(per_ct):
    """Classify cell types into reporting tiers based on per-CT R².

    Parameters
    ----------
    per_ct : pd.DataFrame
        Per-cell-type metrics with at least ``cell_type`` and ``r2`` columns.

    Returns
    -------
    dict
        ``tiers`` : dict mapping cell_type → 'full' | 'partial' | 'skip'
        ``full_cts`` : list of cell types with R² > 0.3
        ``partial_cts`` : list with 0.1 <= R² <= 0.3
        ``skip_cts`` : list with R² < 0.1
        ``any_signal`` : True if at least one CT has R² > 0.1
        ``has_full`` : True if at least one CT has R² > 0.3
    """
    tiers = {}
    full_cts, partial_cts, skip_cts = [], [], []

    for _, row in per_ct.iterrows():
        ct = row['cell_type']
        r2 = row['r2']
        if r2 > 0.3:
            tiers[ct] = _TIER_FULL
            full_cts.append(ct)
        elif r2 >= 0.1:
            tiers[ct] = _TIER_PARTIAL
            partial_cts.append(ct)
        else:
            tiers[ct] = _TIER_SKIP
            skip_cts.append(ct)

    return {
        'tiers': tiers,
        'full_cts': full_cts,
        'partial_cts': partial_cts,
        'skip_cts': skip_cts,
        'any_signal': len(full_cts) + len(partial_cts) > 0,
        'has_full': len(full_cts) > 0,
    }


# ---------------------------------------------------------------------------
# Enhanced results reporting
# ---------------------------------------------------------------------------

def print_enhanced_results(per_ct, adata, adata_full=None,
                           cell_type_col='cell_type',
                           age_col='age_months',
                           flat_mode=False,
                           tier_info=None,
                           training_mode=None):
    """Print an enhanced per-cell-type results table with age coverage,
    excluded cells summary, well-covered R², tier classification, and
    training mode (full/focused) information.

    Parameters
    ----------
    per_ct : pd.DataFrame
        Per-cell-type metrics (from evaluate_test_set), with columns
        ``cell_type``, ``r2``, ``mae``, ``n_cells``.
    adata : AnnData
        The filtered dataset used for training (include_in_analysis=True).
    adata_full : AnnData or None
        The full dataset *before* include_in_analysis filtering.
        If provided, excluded cell counts are reported.
    cell_type_col, age_col : str
        Column names.
    flat_mode : bool
        If True, note that flat mode was used.

    Returns
    -------
    dict
        ``overall_r2`` : float (from per_ct)
        ``well_covered_r2`` : float or None
        ``n_excluded`` : int
        ``n_used`` : int
    """
    print("\n" + "=" * 60)
    # Build mode label
    if flat_mode:
        mode_label = "FLAT MODE"
    elif training_mode and training_mode.get('mode') == 'focused':
        n_inc = len(training_mode.get('included_types', []))
        n_total_ct = training_mode.get('cell_types_assessed', '?')
        mode_label = f"FOCUSED MODE — {n_inc}/{n_total_ct} cell types"
    else:
        mode_label = "FULL MODE"
    print(f"ENHANCED RESULTS SUMMARY ({mode_label})")
    print("=" * 60)

    # Build age coverage per cell type from training data
    ct_ages = adata.obs.groupby(cell_type_col)[age_col].apply(
        lambda s: sorted(s.unique())).to_dict()

    # Tier labels
    tier_labels = {}
    if tier_info is not None:
        tier_labels = tier_info.get('tiers', {})

    # ── Pre-compute the three R² values ──────────────────────────
    # 1. Overall R² (unweighted mean across all cell types)
    overall_r2 = float(per_ct['r2'].mean())

    # 2. Well-covered R² (N-weighted, only cell types with 4+ ages)
    well_covered_cts = []
    for _, row in per_ct.iterrows():
        ct = row['cell_type']
        ages = ct_ages.get(ct, [])
        if len(ages) >= 4:
            well_covered_cts.append(ct)

    well_covered_r2 = None
    if well_covered_cts:
        wc_df = per_ct[per_ct['cell_type'].isin(well_covered_cts)]
        if len(wc_df) > 0 and 'n_cells' in wc_df.columns:
            total_wc = wc_df['n_cells'].sum()
            if total_wc > 0:
                well_covered_r2 = float(
                    (wc_df['r2'] * wc_df['n_cells']).sum() / total_wc)

    # 3. Top-tier mean R² (mean across FULL tier cell types, R² > 0.3)
    top_tier_r2 = None
    full_cts = tier_info.get('full_cts', []) if tier_info else []
    if full_cts:
        full_df = per_ct[per_ct['cell_type'].isin(full_cts)]
        if len(full_df) > 0:
            top_tier_r2 = float(full_df['r2'].mean())

    # ── Print R² summary block at top ────────────────────────────
    print(f"\n  Overall R²:        {overall_r2:.4f}  (all test cells, unweighted per-CT mean)")
    if well_covered_r2 is not None:
        n_wc = len(well_covered_cts)
        if n_wc < len(per_ct):
            print(f"  Well-covered R²:   {well_covered_r2:.4f}  "
                  f"(4+ ages, N-weighted, {n_wc}/{len(per_ct)} types)")
        else:
            print(f"  Well-covered R²:   {well_covered_r2:.4f}  "
                  f"(all {n_wc} types have 4+ ages, N-weighted)")
    if top_tier_r2 is not None:
        print(f"  Top-tier mean R²:  {top_tier_r2:.4f}  "
              f"(mean of {len(full_cts)} types with R²>0.3: "
              f"{', '.join(full_cts)})")

    # ── Per-cell-type table ──────────────────────────────────────
    _TIER_DISPLAY = {
        'full': 'FULL',
        'partial': 'PARTIAL',
        'skip': 'SKIP',
    }

    print(f"\n  {'Cell Type':<25s} {'R²':>7s} {'MAE':>7s} {'N_cells':>8s} {'Tier':>8s}   Ages covered")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*8} {'-'*8}   {'-'*25}")

    for _, row in per_ct.iterrows():
        ct = row['cell_type']
        r2 = row['r2']
        mae = row.get('mae', float('nan'))
        n = int(row.get('n_cells', 0))
        ages = ct_ages.get(ct, [])
        ages_str = ','.join(str(int(a)) if a == int(a) else str(a) for a in ages)
        n_ages = len(ages)
        tier_str = _TIER_DISPLAY.get(tier_labels.get(ct, ''), '')
        print(f"  {ct:<25s} {r2:>7.4f} {mae:>7.2f} {n:>8,d} {tier_str:>8s}   {ages_str} ({n_ages} ages)")

    # Excluded cells
    n_used = adata.n_obs
    n_excluded = 0
    if adata_full is not None:
        n_total = adata_full.n_obs
        n_excluded = n_total - n_used
        if n_excluded > 0:
            print(f"  {'Excluded cells':<25s} {'--':>7s} {'--':>7s} {n_excluded:>8,d} {'--':>8s}   (sparse timepoints)")
        print(f"\n  Total used: {n_used:,} / {n_total:,} ({100*n_used/n_total:.1f}%)")
    else:
        print(f"\n  Total used: {n_used:,} cells")

    # Tier summary
    if tier_info is not None:
        full = tier_info.get('full_cts', [])
        partial = tier_info.get('partial_cts', [])
        skip = tier_info.get('skip_cts', [])
        print(f"\n  Reporting tiers:")
        print(f"    FULL report    (R²>0.3, gene programs + plots): "
              f"{len(full)} types" + (f" — {', '.join(full)}" if full else ""))
        print(f"    PARTIAL report (R²=0.1–0.3, summary only):      "
              f"{len(partial)} types" + (f" — {', '.join(partial)}" if partial else ""))
        print(f"    SKIP           (R²<0.1, no aging signal):        "
              f"{len(skip)} types" + (f" — {', '.join(skip)}" if skip else ""))

        if not tier_info.get('any_signal'):
            print(f"\n  No cell types showed significant aging signal in this tissue.")
            print(f"  This may indicate the tissue does not carry a strong transcriptomic")
            print(f"  aging signature, or that more data is needed.")
            print(f"  Skipping downstream gene program and ablation analyses.")

    if flat_mode:
        print(f"\n  Note: Flat mode was used (single shared head, no per-CT stage 2).")

    # Focused mode: show excluded types and encoder note
    if training_mode and training_mode.get('mode') == 'focused':
        excl = training_mode.get('excluded_types', {})
        if excl:
            print(f"\n  Excluded cell types (insufficient coverage):")
            for ct, reason in excl.items():
                print(f"    {ct}: excluded — {reason}")
        n_inc = len(training_mode.get('included_types', []))
        n_tot = training_mode.get('cell_types_assessed', '?')
        print(f"\n  Shared encoder gene programs not reported — model trained on a subset")
        print(f"  of cell types ({n_inc}/{n_tot}) due to insufficient coverage in remaining")
        print(f"  types. Tissue-level aging signatures require broader cell type representation.")

    print("=" * 60)

    return {
        'n_excluded': n_excluded,
        'n_used': n_used,
        'well_covered_r2': well_covered_r2,
    }


# ---------------------------------------------------------------------------
# Post-training diagnostics
# ---------------------------------------------------------------------------

def diagnose_training_fit(history_stage1, history_stage2, test_metrics,
                          train_dataset=None):
    """Post-training diagnostics for overfitting / underfitting.

    Parameters
    ----------
    history_stage1 : dict
        Keys: train_loss, val_loss, val_r2, lr (lists per epoch).
    history_stage2 : dict
        Keys: cell_type → {train_loss, val_loss} (lists per epoch).
    test_metrics : dict
        Overall test metrics with at least 'r2'.
    train_dataset : optional
        Training dataset with .cell_types attribute for per-CT counts.

    Returns
    -------
    warnings : list[str]
        List of diagnostic warning strings (empty if all OK).
    """
    warnings = []

    print("\n" + "=" * 60)
    print("Post-Training Diagnostics")
    print("=" * 60)

    # --- Stage 1: overfitting / underfitting ---
    if history_stage1.get('train_loss') and history_stage1.get('val_loss'):
        final_train = history_stage1['train_loss'][-1]
        final_val = history_stage1['val_loss'][-1]
        best_val_r2 = max(history_stage1.get('val_r2', [0]))

        if final_train > 0:
            ratio = final_val / final_train
            print(f"  Stage 1 final train/val loss: {final_train:.4f} / {final_val:.4f} "
                  f"(ratio={ratio:.2f})")

            if ratio > 2.0:
                msg = (f"WARNING: Stage 1 overfitting detected "
                       f"(val/train loss ratio = {ratio:.2f}). "
                       f"Consider adding more data or increasing regularization.")
                warnings.append(msg)
                print(f"  ** {msg}")

            if ratio < 1.05 and best_val_r2 < 0.1:
                msg = (f"WARNING: Stage 1 may be underfitting "
                       f"(val/train ratio = {ratio:.2f}, best val R² = {best_val_r2:.3f}). "
                       f"The dataset may not have enough signal for this architecture.")
                warnings.append(msg)
                print(f"  ** {msg}")

    # --- LR collapse ---
    if history_stage1.get('lr') and len(history_stage1['lr']) >= 2:
        initial_lr = history_stage1['lr'][0]
        final_lr = history_stage1['lr'][-1]
        if initial_lr > 0 and final_lr < initial_lr * 0.01:
            msg = (f"WARNING: Learning rate collapsed from {initial_lr:.6f} to "
                   f"{final_lr:.6f} ({final_lr/initial_lr:.1%} of initial). "
                   f"May need higher initial LR or less aggressive scheduler.")
            warnings.append(msg)
            print(f"  ** {msg}")

    # --- Stage 2: per-CT overfitting ---
    for ct, ct_hist in history_stage2.items():
        if ct_hist.get('train_loss') and ct_hist.get('val_loss'):
            ct_train = ct_hist['train_loss'][-1]
            ct_val = ct_hist['val_loss'][-1]
            if ct_train > 0:
                ct_ratio = ct_val / ct_train
                if ct_ratio > 2.0:
                    msg = (f"WARNING: Cell type '{ct}' head is overfitting "
                           f"(val/train ratio = {ct_ratio:.2f}).")
                    warnings.append(msg)
                    print(f"  ** {msg}")

    # --- Small CT sample warning ---
    if train_dataset is not None and hasattr(train_dataset, 'cell_types'):
        ct_series = pd.Series(train_dataset.cell_types)
        ct_counts = ct_series.value_counts()
        small_cts = ct_counts[ct_counts < 50]
        for ct, count in small_cts.items():
            msg = (f"WARNING: Cell type '{ct}' has only {count} training cells. "
                   f"Results for this type may be unreliable.")
            warnings.append(msg)
            print(f"  ** {msg}")

    # --- Test R² summary ---
    test_r2 = test_metrics.get('r2', None)
    if test_r2 is not None:
        print(f"\n  Overall test R²: {test_r2:.4f}")

    if not warnings:
        print("  No issues detected.")
    else:
        print(f"\n  {len(warnings)} diagnostic warning(s) raised.")

    print("=" * 60)

    return warnings
