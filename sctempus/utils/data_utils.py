"""
Data Utilities
==============
Functions for loading, saving, validating, and splitting single-cell datasets.
Designed for scalability with 20M+ cells using sparse matrices and backed mode.
"""

import os
import numpy as np
import pandas as pd
import anndata as ad
import yaml
from typing import List, Optional, Tuple, Dict
from scipy import sparse


def load_config(config_path: str = "config.yaml") -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print(f"[Data] Loaded config from {config_path}")
    return config


def load_dataset(path: str, name: Optional[str] = None,
                 backed: Optional[str] = None) -> ad.AnnData:
    """Load h5ad dataset, optionally in backed mode for large files."""
    display = name or os.path.basename(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    print(f"[Data] Loading {display}...")
    if backed:
        adata = ad.read_h5ad(path, backed=backed)
    else:
        adata = ad.read_h5ad(path)
    print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")

    obs_cols = list(adata.obs.columns)
    print(f"  Obs columns: {obs_cols[:10]}{'...' if len(obs_cols) > 10 else ''}")

    for col in ['age_months', 'age', 'cell_type', 'cell_ontology_class']:
        if col in adata.obs.columns:
            unique = adata.obs[col].nunique()
            print(f"  {col}: {unique} unique values")

    return adata


def save_dataset(adata: ad.AnnData, path: str, description: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    desc = f" ({description})" if description else ""
    print(f"[Data] Saving{desc} to {path}...")
    adata.write_h5ad(path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Saved: {adata.shape[0]} cells x {adata.shape[1]} genes ({size_mb:.1f} MB)")


def find_common_genes(adata_list: List[ad.AnnData]) -> list:
    if not adata_list:
        return []
    gene_sets = [set(a.var_names) for a in adata_list]
    common = gene_sets[0]
    for gs in gene_sets[1:]:
        common = common.intersection(gs)
    result = sorted(list(common))
    print(f"[Data] Found {len(result)} common genes across {len(adata_list)} datasets")
    return result


def harmonize_age_group(age_months: float, config: dict) -> str:
    """Map numeric age in months to harmonized age group."""
    ag = config.get('age_groups', {})
    young_max = ag.get('young_max', 4)
    mid_min = ag.get('mid_min', 6)
    mid_max = ag.get('mid_max', 12)
    old_min = ag.get('old_min', 20)

    if np.isnan(age_months):
        return 'unknown'
    if age_months <= young_max:
        return 'young'
    elif mid_min <= age_months <= mid_max:
        return 'mid'
    elif age_months >= old_min:
        return 'old'
    else:
        return 'unknown'


def standardize_metadata(adata: ad.AnnData, dataset_name: str,
                         config: dict) -> ad.AnnData:
    """Standardize metadata columns across datasets."""
    adata.obs['dataset'] = dataset_name

    # Ensure age_months exists
    if 'age_months' not in adata.obs.columns:
        for alias in ['age', 'Age', 'age_month']:
            if alias in adata.obs.columns:
                print(f"  [{dataset_name}] '{alias}' -> 'age_months'")
                adata.obs['age_months'] = adata.obs[alias]
                break

    # Parse age to numeric
    if 'age_months' in adata.obs.columns:
        adata.obs['age_months'] = _parse_age_to_numeric(adata.obs['age_months'])

    # Harmonize age groups
    if 'age_months' in adata.obs.columns:
        adata.obs['age_group'] = adata.obs['age_months'].apply(
            lambda x: harmonize_age_group(x, config)
        ).astype('category')
        print(f"  [{dataset_name}] age_group distribution: "
              f"{dict(adata.obs['age_group'].value_counts())}")

    # Ensure cell_type exists
    if 'cell_type' not in adata.obs.columns:
        for alias in ['cell_ontology_class', 'CellType', 'celltype',
                       'cell_type_original']:
            if alias in adata.obs.columns:
                print(f"  [{dataset_name}] '{alias}' -> 'cell_type'")
                adata.obs['cell_type'] = adata.obs[alias]
                break

    # Ensure batch column
    if 'batch' not in adata.obs.columns:
        if 'mouse_id' in adata.obs.columns:
            adata.obs['batch'] = (adata.obs['dataset'].astype(str) + '_' +
                                  adata.obs['mouse_id'].astype(str))
        else:
            adata.obs['batch'] = dataset_name

    # Ensure sample_id
    if 'sample_id' not in adata.obs.columns:
        adata.obs['sample_id'] = adata.obs.get('batch', dataset_name)

    return adata


def _parse_age_to_numeric(series: pd.Series) -> pd.Series:
    try:
        return series.astype(float)
    except (ValueError, TypeError):
        pass

    # Map common string age labels to months
    _age_label_map = {'young': 7.5, 'old': 22.5, 'mid': 12.0}

    def _parse_one(val):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        s = str(val).strip().lower()
        if s in _age_label_map:
            return _age_label_map[s]
        if s.endswith('y'):
            try:
                return float(s[:-1]) * 12.0
            except ValueError:
                pass
        if s.endswith('m'):
            s = s[:-1]
        try:
            return float(s)
        except ValueError:
            return np.nan

    return series.map(_parse_one).astype(float)


def validate_adata(adata: ad.AnnData,
                   required_obs: Optional[List[str]] = None) -> bool:
    if required_obs is None:
        required_obs = ['age_months', 'cell_type', 'dataset']

    valid = True
    for col in required_obs:
        if col not in adata.obs.columns:
            aliases = {
                'age_months': ['age', 'Age', 'age_month'],
                'cell_type': ['cell_ontology_class', 'CellType', 'celltype'],
                'dataset': ['batch', 'source'],
            }
            found = False
            for alias in aliases.get(col, []):
                if alias in adata.obs.columns:
                    print(f"  [Validate] '{col}' not found, using alias '{alias}'")
                    adata.obs[col] = adata.obs[alias]
                    found = True
                    break
            if not found:
                print(f"  [Validate] WARNING: Required column '{col}' not found!")
                valid = False
        else:
            print(f"  [Validate] '{col}': OK ({adata.obs[col].nunique()} unique)")
    return valid


def create_stratified_splits(
    adata: ad.AnnData,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42
) -> Tuple[ad.AnnData, ad.AnnData, ad.AnnData]:
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    np.random.seed(seed)
    ct_col = 'cell_type' if 'cell_type' in adata.obs.columns else 'cell_ontology_class'
    age_col = 'age_months' if 'age_months' in adata.obs.columns else 'age'

    if ct_col not in adata.obs.columns:
        indices = np.random.permutation(adata.n_obs)
        n_train = int(train_frac * len(indices))
        n_val = int(val_frac * len(indices))
        return (adata[indices[:n_train]].copy(),
                adata[indices[n_train:n_train + n_val]].copy(),
                adata[indices[n_train + n_val:]].copy())

    strat_key = adata.obs[ct_col].astype(str)
    if age_col in adata.obs.columns:
        strat_key = strat_key + "_" + adata.obs[age_col].astype(str)

    train_idx, val_idx, test_idx = [], [], []

    for group_name in strat_key.unique():
        group_indices = np.where(strat_key == group_name)[0]
        np.random.shuffle(group_indices)
        n = len(group_indices)
        n_train = max(1, int(train_frac * n))
        n_val = max(1, int(val_frac * n))
        train_idx.extend(group_indices[:n_train])
        val_idx.extend(group_indices[n_train:n_train + n_val])
        test_idx.extend(group_indices[n_train + n_val:])

    train_adata = adata[train_idx].copy()
    val_adata = adata[val_idx].copy()
    test_adata = adata[test_idx].copy()

    print(f"[Data] Stratified split (seed={seed}):")
    print(f"  Train: {train_adata.n_obs} ({100*train_adata.n_obs/adata.n_obs:.1f}%)")
    print(f"  Val:   {val_adata.n_obs} ({100*val_adata.n_obs/adata.n_obs:.1f}%)")
    print(f"  Test:  {test_adata.n_obs} ({100*test_adata.n_obs/adata.n_obs:.1f}%)")
    return train_adata, val_adata, test_adata


def filter_celltypes_pretrain(adata, min_cells=30, min_age_groups=2,
                               min_cells_per_age=10,
                               cell_type_col='cell_type',
                               age_col='age_months'):
    ct_counts = adata.obs[cell_type_col].value_counts()
    age_groups = adata.obs.groupby(cell_type_col)[age_col].nunique()
    per_age_counts = (adata.obs.groupby([cell_type_col, age_col])
                      .size().reset_index(name='n'))

    # ── Pass 1: drop sparse age-celltype pairs ────────────────
    drop_mask = pd.Series(False, index=adata.obs.index)
    for ct in ct_counts.index:
        ct_per_age = per_age_counts[per_age_counts[cell_type_col] == ct]
        sparse = ct_per_age[ct_per_age['n'] < min_cells_per_age]
        if len(sparse) > 0:
            sparse_detail = ', '.join(
                f"{row[age_col]:.0f}m={row['n']}"
                for _, row in sparse.iterrows()
            )
            n_drop = sparse['n'].sum()
            print(f"  [Sparse-age drop] {ct}: dropping {n_drop} cells "
                  f"at sparse ages ({sparse_detail})")
            for _, row in sparse.iterrows():
                mask = ((adata.obs[cell_type_col] == ct) &
                        (adata.obs[age_col] == row[age_col]))
                drop_mask |= mask

    if drop_mask.any():
        n_before = adata.n_obs
        adata = adata[~drop_mask].copy()
        print(f"  [Sparse-age drop] Removed {drop_mask.sum()} cells total, "
              f"{n_before} → {adata.n_obs}")

    # ── Pass 2: remove cell types failing min_cells / min_age_groups ──
    ct_counts = adata.obs[cell_type_col].value_counts()
    age_groups = adata.obs.groupby(cell_type_col)[age_col].nunique()

    remove = {}
    for ct in ct_counts.index:
        reasons = []
        if ct_counts[ct] < min_cells:
            reasons.append(f"too few cells ({ct_counts[ct]}<{min_cells})")
        n_ages = age_groups.get(ct, 0)
        if n_ages < min_age_groups:
            reasons.append(f"insufficient age coverage ({n_ages} groups)")
        if reasons:
            remove[ct] = '; '.join(reasons)

    if remove:
        keep_mask = ~adata.obs[cell_type_col].isin(remove.keys())
        adata = adata[keep_mask].copy()
        print(f"  [Pre-train filter] Removed {len(remove)} cell type(s):")
        for ct, reason in remove.items():
            print(f"    {ct}: {reason}")
        print(f"  Remaining: {adata.n_obs} cells, "
              f"{adata.obs[cell_type_col].nunique()} cell types")
    else:
        print("  [Pre-train filter] All cell types passed.")

    return adata, remove


def mark_sparse_timepoints(adata, min_cells_per_age=10,
                            cell_type_col='cell_type', age_col='age_months'):
    """Mark cells in sparse age x celltype pairs as excluded.

    Unlike filter_celltypes_pretrain(), this NEVER removes entire cell types.
    Only specific timepoints with < min_cells_per_age cells get marked.
    The cell type stays in analysis at all well-represented ages.
    """
    adata.obs['include_in_analysis'] = True
    excluded = {}

    per_age_counts = adata.obs.groupby([cell_type_col, age_col]).size().reset_index(name='n')
    for _, row in per_age_counts.iterrows():
        if row['n'] < min_cells_per_age:
            mask = ((adata.obs[cell_type_col] == row[cell_type_col]) &
                    (adata.obs[age_col] == row[age_col]))
            adata.obs.loc[mask, 'include_in_analysis'] = False
            ct = row[cell_type_col]
            excluded.setdefault(ct, []).append(f"{row[age_col]:.0f}m ({row['n']} cells)")

    n_excluded = (~adata.obs['include_in_analysis']).sum()
    print(f"  [Timepoint marking] {n_excluded} cells marked as exclude "
          f"across {len(excluded)} cell types")
    for ct, details in sorted(excluded.items()):
        print(f"    {ct}: {', '.join(details)}")

    return adata, excluded


def assess_dataset_suitability(
    adata,
    cell_type_col: str = 'cell_type',
    age_col: str = 'age_months',
    min_cell_types: int = 3,
    min_ages: int = 4,
    min_cells_per_type: int = 50,
    min_cells_total: int = 1000,
) -> dict:
    """Assess whether a dataset is suitable for scTempus training.

    Checks dataset composition for properties that predict model success:
    functional diversity of cell types, age coverage, sample sizes, and balance.

    Returns a dict with verdict (PASS/WARN/FAIL), issues list, metrics, and
    per-type summary DataFrame.
    """
    obs = adata.obs
    issues = []

    # --- Basic counts ---
    n_cells = adata.n_obs
    cell_types = obs[cell_type_col].unique()
    n_cell_types = len(cell_types)
    ages = sorted(obs[age_col].dropna().unique())
    n_ages = len(ages)

    # Per-type stats
    ct_counts = obs[cell_type_col].value_counts()
    ct_age_coverage = obs.groupby(cell_type_col)[age_col].nunique()
    per_type_df = pd.DataFrame({
        'cell_type': ct_counts.index,
        'n_cells': ct_counts.values,
        'n_ages': [ct_age_coverage.get(ct, 0) for ct in ct_counts.index],
    })
    per_type_df['frac_ages'] = per_type_df['n_ages'] / max(n_ages, 1)
    per_type_df['frac_total'] = per_type_df['n_cells'] / max(n_cells, 1)
    per_type_df = per_type_df.sort_values('n_cells', ascending=False).reset_index(drop=True)

    # --- Derived metrics ---
    min_ct_cells = int(ct_counts.min()) if len(ct_counts) > 0 else 0
    mean_age_coverage = float(per_type_df['frac_ages'].mean()) if len(per_type_df) > 0 else 0.0
    max_type_dominance = float(per_type_df['frac_total'].max()) if len(per_type_df) > 0 else 0.0

    # Age balance: 1 - max_age_fraction
    age_counts = obs[age_col].value_counts()
    max_age_frac = float(age_counts.max() / n_cells) if n_cells > 0 else 1.0
    age_balance = 1.0 - max_age_frac

    # Shannon-based effective number of types
    if n_cell_types > 0 and n_cells > 0:
        props = ct_counts.values / ct_counts.values.sum()
        props = props[props > 0]
        shannon = -np.sum(props * np.log(props))
        effective_n_types = float(np.exp(shannon))
    else:
        effective_n_types = 0.0

    # --- Checks ---
    # 1. Cell type diversity
    if n_cell_types < min_cell_types:
        issues.append({
            "level": "FAIL", "check": "Cell type diversity",
            "message": f"Only {n_cell_types} cell types (minimum {min_cell_types})",
            "detail": f"The shared encoder needs ≥{min_cell_types} diverse cell types to learn generalisable features."
        })
    elif n_cell_types < 5:
        issues.append({
            "level": "WARN", "check": "Cell type diversity",
            "message": f"Only {n_cell_types} cell types (recommend ≥5 for robust shared encoder learning)",
            "detail": "More cell types improve the shared encoder's ability to learn generalisable aging features."
        })

    # 2. Age timepoints
    if n_ages < 3:
        issues.append({
            "level": "FAIL", "check": "Age timepoints",
            "message": f"Only {n_ages} distinct ages (minimum 3)",
            "detail": "Too few ages means the model learns categories, not continuous regression."
        })
    elif n_ages < 5:
        issues.append({
            "level": "WARN", "check": "Age timepoints",
            "message": f"Only {n_ages} distinct ages (recommend ≥5 for robust regression)",
            "detail": "More age timepoints help the model learn continuous age regression rather than memorising categories."
        })

    # 3. Age coverage per type
    if mean_age_coverage < 0.40:
        issues.append({
            "level": "FAIL", "check": "Age coverage per type",
            "message": f"Mean age coverage {mean_age_coverage:.2f} (minimum 0.40)",
            "detail": "Many cell types are missing from multiple ages, preventing their heads from learning regression."
        })
    elif mean_age_coverage < 0.60:
        issues.append({
            "level": "WARN", "check": "Age coverage per type",
            "message": f"Mean age coverage {mean_age_coverage:.2f} (recommend ≥0.60)",
            "detail": "Some cell types are missing from several ages, which may reduce per-type prediction quality."
        })

    # 4. Total cells
    if n_cells < 500:
        issues.append({
            "level": "FAIL", "check": "Total cells",
            "message": f"Only {n_cells:,} cells (minimum 500)",
            "detail": "Insufficient training data for the hierarchical model."
        })
    elif n_cells < 2000:
        issues.append({
            "level": "WARN", "check": "Total cells",
            "message": f"Only {n_cells:,} cells (recommend ≥2,000)",
            "detail": "More cells generally improve model performance, especially for rare cell types."
        })

    # 5. Min cells per type
    if min_ct_cells < 30:
        issues.append({
            "level": "FAIL", "check": "Min cells per type",
            "message": f"Smallest cell type has {min_ct_cells} cells (minimum 30)",
            "detail": "Very small cell types tend to overfit during stage 2 fine-tuning."
        })
    elif min_ct_cells < 100:
        issues.append({
            "level": "WARN", "check": "Min cells per type",
            "message": f"Smallest cell type has {min_ct_cells} cells (recommend ≥100)",
            "detail": "Small cell types may have noisy predictions in stage 2."
        })

    # 6. Type dominance
    if max_type_dominance > 0.50:
        dominant_ct = ct_counts.index[0]
        issues.append({
            "level": "FAIL", "check": "Type dominance",
            "message": f"{dominant_ct} comprises {max_type_dominance:.0%} of cells (maximum 50%)",
            "detail": "One dominant type starves others during shared encoder training."
        })
    elif max_type_dominance > 0.35:
        dominant_ct = ct_counts.index[0]
        issues.append({
            "level": "WARN", "check": "Type dominance",
            "message": f"{dominant_ct} comprises {max_type_dominance:.0%} of cells (recommend <35%)",
            "detail": "A large imbalance may bias the shared encoder toward the dominant type."
        })

    # 7. Age balance
    if max_age_frac > 0.50:
        dominant_age = age_counts.index[0]
        issues.append({
            "level": "FAIL", "check": "Age balance",
            "message": f"Age {dominant_age} comprises {max_age_frac:.0%} of cells (maximum 50%)",
            "detail": "Skewed age distribution biases predictions toward the dominant age."
        })
    elif max_age_frac > 0.35:
        dominant_age = age_counts.index[0]
        issues.append({
            "level": "WARN", "check": "Age balance",
            "message": f"Age {dominant_age} comprises {max_age_frac:.0%} of cells (recommend <35%)",
            "detail": "Moderate age skew may bias predictions."
        })

    # 8. Effective diversity
    if effective_n_types < 2.5:
        issues.append({
            "level": "FAIL", "check": "Effective diversity",
            "message": f"Effective diversity {effective_n_types:.1f} types (minimum 2.5)",
            "detail": "Shannon-based effective number of types is very low — types may be highly unbalanced."
        })
    elif effective_n_types < 4.0:
        issues.append({
            "level": "WARN", "check": "Effective diversity",
            "message": f"Effective diversity {effective_n_types:.1f} types (recommend ≥4.0)",
            "detail": "Low effective diversity suggests cell type counts are unbalanced."
        })

    # 9. Age gaps per type (cell types completely missing from specific ages)
    ct_age_matrix = obs.groupby([cell_type_col, age_col]).size().unstack(fill_value=0)
    types_with_gaps = int((ct_age_matrix == 0).any(axis=1).sum())
    frac_with_gaps = types_with_gaps / max(n_cell_types, 1)
    if frac_with_gaps > 0.50:
        issues.append({
            "level": "WARN", "check": "Age gaps per type",
            "message": f"{types_with_gaps}/{n_cell_types} cell types missing cells at ≥1 age ({frac_with_gaps:.0%})",
            "detail": "Cell types completely absent from specific ages cannot learn continuous regression across the full age range. Adaptive regularization will compensate automatically; consider dropping sparse ages for further improvement."
        })
    elif frac_with_gaps > 0.25:
        gap_types = ct_age_matrix.index[(ct_age_matrix == 0).any(axis=1)].tolist()
        issues.append({
            "level": "WARN", "check": "Age gaps per type",
            "message": f"{types_with_gaps}/{n_cell_types} cell types missing cells at ≥1 age ({frac_with_gaps:.0%})",
            "detail": f"Types with gaps: {', '.join(str(t) for t in gap_types[:5])}{'...' if len(gap_types) > 5 else ''}. These types cannot learn full-range regression."
        })

    # --- Verdict ---
    if any(i["level"] == "FAIL" for i in issues):
        verdict = "FAIL"
    elif any(i["level"] == "WARN" for i in issues):
        verdict = "WARN"
    else:
        verdict = "PASS"

    metrics = {
        "n_cells": n_cells,
        "n_cell_types": n_cell_types,
        "n_ages": n_ages,
        "ages": [float(a) for a in ages],
        "min_cells_per_type": min_ct_cells,
        "mean_age_coverage": round(mean_age_coverage, 3),
        "max_type_dominance": round(max_type_dominance, 3),
        "effective_n_types": round(effective_n_types, 2),
        "age_balance": round(age_balance, 3),
        "types_with_age_gaps": types_with_gaps,
        "frac_types_with_age_gaps": round(frac_with_gaps, 3),
    }

    report = {
        "verdict": verdict,
        "issues": issues,
        "metrics": metrics,
        "per_type_summary": per_type_df,
    }

    return report


def print_suitability_report(report: dict) -> None:
    """Print a formatted suitability report to console."""
    m = report["metrics"]
    verdict = report["verdict"]
    issues = report["issues"]
    per_type_df = report["per_type_summary"]

    print("\n" + "=" * 60)
    print("scTempus Dataset Suitability Assessment")
    print("=" * 60)
    print(f"  Verdict: {verdict}")

    if issues:
        print("\n  Issues:")
        for iss in issues:
            print(f"    [{iss['level']}] {iss['check']}: {iss['message']}")
    else:
        print("\n  No issues detected.")

    print(f"\n  Dataset summary:")
    print(f"    Cells: {m['n_cells']:,}  |  Cell types: {m['n_cell_types']}  |  Ages: {m['n_ages']}")
    print(f"    Effective diversity: {m['effective_n_types']:.1f} types (Shannon)")
    print(f"    Age balance: {m['age_balance']:.2f}" +
          (" (good)" if m['age_balance'] >= 0.65 else
           " (moderate)" if m['age_balance'] >= 0.50 else " (poor)"))
    print(f"    Mean age coverage per type: {m['mean_age_coverage']:.2f}")

    print(f"\n  Per-type breakdown:")
    for _, row in per_type_df.iterrows():
        ct = row['cell_type']
        n = int(row['n_cells'])
        n_a = int(row['n_ages'])
        total_ages = m['n_ages']
        frac = row['frac_total']
        print(f"    {ct:<25s} {n:>5,d}  {n_a}/{total_ages} ages  {frac:>5.1%}")

    print("=" * 60 + "\n")


def save_suitability_report(report: dict, path: str) -> None:
    """Save suitability report to JSON (excluding the DataFrame)."""
    import json
    serializable = {
        "verdict": report["verdict"],
        "issues": report["issues"],
        "metrics": report["metrics"],
        "per_type_summary": report["per_type_summary"].to_dict(orient='records'),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"  Suitability report saved to {path}")


def load_qc_failed_celltypes(results_dir: str) -> list:
    """Load list of QC-failed cell types from model performance directory.

    Args:
        results_dir: Path to results directory (e.g., 05_results).

    Returns:
        List of cell type names that failed technical QC,
        or empty list if no QC file exists.
    """
    import os
    qc_path = os.path.join(results_dir, 'model_performance',
                           'celltype_technical_qc.csv')
    if not os.path.exists(qc_path):
        return []

    qc_df = pd.read_csv(qc_path)
    if 'technically_failed' not in qc_df.columns:
        return []

    failed = qc_df[qc_df['technically_failed'] == True]['cell_type'].tolist()
    if failed:
        print(f"  [Data] Loaded {len(failed)} QC-failed cell types from {qc_path}")
    return failed
