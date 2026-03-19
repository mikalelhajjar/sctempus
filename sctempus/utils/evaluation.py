"""
Evaluation Utilities
====================
Regression metrics, silhouette scores, gene-age correlations, batch residuals, bootstrap CI.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from scipy import stats
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, silhouette_score
from tqdm import tqdm


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute comprehensive regression metrics.

    Args:
        y_true: True age values.
        y_pred: Predicted age values.

    Returns:
        Dict with r2, mae, rmse, pearson_r, spearman_rho.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    pearson_r, pearson_p = stats.pearsonr(y_true, y_pred)
    spearman_rho, spearman_p = stats.spearmanr(y_true, y_pred)

    return {
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_rho': spearman_rho,
        'spearman_p': spearman_p,
    }


def compute_per_celltype_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cell_types: list
) -> pd.DataFrame:
    """
    Compute regression metrics broken down by cell type.

    Args:
        y_true: True age values.
        y_pred: Predicted age values.
        cell_types: Cell type labels for each sample.

    Returns:
        DataFrame with columns: cell_type, r2, mae, rmse, n_cells.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    results = []
    for ct in sorted(set(cell_types)):
        mask = np.array([c == ct for c in cell_types])
        n = mask.sum()
        if n < 3:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        try:
            r2 = r2_score(yt, yp)
        except ValueError:
            r2 = np.nan
        mae = mean_absolute_error(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        results.append({'cell_type': ct, 'r2': r2, 'mae': mae, 'rmse': rmse, 'n_cells': n})

    return pd.DataFrame(results)


def compute_silhouette(adata, label_key: str, embedding_key: str = "X_pca") -> float:
    """
    Compute silhouette score for a given label in embedding space.

    Args:
        adata: AnnData with embedding in .obsm.
        label_key: Column in .obs to use as labels.
        embedding_key: Key in .obsm for the embedding.

    Returns:
        Mean silhouette score.
    """
    if embedding_key not in adata.obsm:
        print(f"  WARNING: '{embedding_key}' not found in .obsm")
        return 0.0
    if label_key not in adata.obs.columns:
        print(f"  WARNING: '{label_key}' not found in .obs")
        return 0.0

    X = adata.obsm[embedding_key]
    labels = adata.obs[label_key].values

    # Subsample if too large for efficiency
    n = min(5000, len(labels))
    if len(labels) > n:
        idx = np.random.choice(len(labels), n, replace=False)
        X = X[idx]
        labels = labels[idx]

    try:
        score = silhouette_score(X, labels, sample_size=min(n, 5000))
    except Exception as e:
        print(f"  WARNING: Silhouette computation failed: {e}")
        score = 0.0

    return score


def compute_gene_age_correlation(
    adata,
    gene_list: List[str],
    age_col: str = "age_months"
) -> pd.DataFrame:
    """
    Compute Spearman correlation between gene expression and age.

    Args:
        adata: AnnData object.
        gene_list: List of gene names to test.
        age_col: Column name for age in .obs.

    Returns:
        DataFrame with gene, rho, p_value, significant columns.
    """
    from scipy import sparse as sp

    if age_col not in adata.obs.columns:
        print(f"  WARNING: '{age_col}' not found")
        return pd.DataFrame()

    ages = adata.obs[age_col].values.astype(float)
    results = []

    for gene in tqdm(gene_list, desc="Gene-age correlations", leave=False):
        if gene not in adata.var_names:
            results.append({'gene': gene, 'rho': np.nan, 'p_value': np.nan, 'significant': False})
            continue

        expr = adata[:, gene].X
        if sp.issparse(expr):
            expr = expr.toarray()
        expr = expr.flatten()

        rho, p = stats.spearmanr(expr, ages)
        results.append({
            'gene': gene, 'rho': rho, 'p_value': p,
            'significant': p < 0.05 and abs(rho) > 0
        })

    return pd.DataFrame(results)


def compute_batch_residuals(
    adata,
    cell_type: str,
    age,
    batch_key: str,
    gene_list: Optional[List[str]] = None
) -> int:
    """
    Count genes with significant expression differences between batches
    for the same cell type at the same age/age_group.

    Args:
        adata: AnnData object.
        cell_type: Cell type to filter.
        age: Age value or age_group label to filter.
        batch_key: Batch column in .obs.
        gene_list: Genes to test. If None, tests all.

    Returns:
        Number of genes with significant batch differences (p < 0.05).
    """
    from scipy import sparse as sp

    ct_col = 'cell_type' if 'cell_type' in adata.obs.columns else 'cell_ontology_class'
    # Determine which age column matches the provided value
    age_col = 'age_group' if 'age_group' in adata.obs.columns and age in adata.obs['age_group'].values else \
              ('age_months' if 'age_months' in adata.obs.columns else 'age')

    mask = (adata.obs[ct_col] == cell_type) & (adata.obs[age_col] == age)
    subset = adata[mask]

    if subset.n_obs < 10:
        print(f"  WARNING: Too few cells for {cell_type} at age {age}")
        return 0

    batches = subset.obs[batch_key].unique()
    if len(batches) < 2:
        return 0

    batch1 = subset[subset.obs[batch_key] == batches[0]]
    batch2 = subset[subset.obs[batch_key] == batches[1]]

    genes = gene_list if gene_list else list(adata.var_names)
    n_sig = 0
    min_effect = 0.5  # Cohen's d threshold for meaningful difference

    for gene in genes:
        if gene not in adata.var_names:
            continue
        x1 = batch1[:, gene].X
        x2 = batch2[:, gene].X
        if sp.issparse(x1):
            x1 = x1.toarray()
        if sp.issparse(x2):
            x2 = x2.toarray()
        x1, x2 = x1.flatten(), x2.flatten()

        if len(x1) < 3 or len(x2) < 3:
            continue
        try:
            _, p = stats.mannwhitneyu(x1, x2, alternative='two-sided')
            if p < 0.05:
                pooled_std = np.sqrt((np.var(x1) + np.var(x2)) / 2)
                if pooled_std > 1e-10:
                    cohens_d = abs(np.mean(x1) - np.mean(x2)) / pooled_std
                else:
                    cohens_d = 0.0
                if cohens_d >= min_effect:
                    n_sig += 1
        except Exception:
            pass

    return n_sig


def check_celltype_technical_quality(
    per_ct_metrics: pd.DataFrame,
    adata,
    min_cells: int = 30,
    min_age_groups: int = 3,
    min_cells_per_age: int = 10,
    max_mae_zscore: float = 2.0,
    min_r2: float = -0.5,
) -> pd.DataFrame:
    """
    Check if poor cell type performance is due to technical issues.

    Flags cell types that fail any of these technical quality checks:
      1. Too few cells (< min_cells)
      2. Insufficient age coverage (< min_age_groups unique ages)
      3. Too few cells per age group (< min_cells_per_age)
      4. Outlier MAE (z-score > max_mae_zscore)
      5. Negative R2 below threshold

    Args:
        per_ct_metrics: DataFrame from compute_per_celltype_metrics.
        adata: AnnData object with 'cell_type' and 'age_months' in .obs.
        min_cells: Minimum cells required per cell type.
        min_age_groups: Minimum number of distinct age values required.
        min_cells_per_age: Minimum cells required per age group per cell type.
        max_mae_zscore: Z-score threshold for MAE outlier detection.
        min_r2: Floor R2 value; anything below this is flagged.

    Returns:
        DataFrame with QC flags and reasons.
    """
    results = []
    mae_values = per_ct_metrics['mae'].values
    mae_mean = np.nanmean(mae_values)
    mae_std = np.nanstd(mae_values)
    if mae_std < 1e-10:
        mae_std = 1.0

    for _, row in per_ct_metrics.iterrows():
        ct = row['cell_type']
        n_cells = int(row['n_cells'])
        r2 = row['r2']
        mae = row['mae']
        mae_z = (mae - mae_mean) / mae_std

        # Count distinct ages and per-age cell counts for this cell type
        n_ages = 999
        min_age_count = 999
        sparse_detail = ""
        if adata is not None and 'age_months' in adata.obs.columns:
            ct_mask = adata.obs['cell_type'] == ct
            ct_data = adata.obs.loc[ct_mask]
            n_ages = ct_data['age_months'].nunique()
            per_age = ct_data.groupby('age_months').size()
            min_age_count = int(per_age.min()) if len(per_age) > 0 else 0
            sparse = per_age[per_age < min_cells_per_age]
            if len(sparse) > 0:
                sparse_detail = ', '.join(
                    f"{int(age)}m={count}" for age, count in sparse.items()
                )

        flag_low_cells = n_cells < min_cells
        flag_low_age = n_ages < min_age_groups
        flag_sparse_age = min_age_count < min_cells_per_age
        flag_outlier_mae = mae_z > max_mae_zscore
        flag_low_r2 = r2 < min_r2

        failed = (flag_low_cells or flag_low_age or flag_sparse_age
                  or flag_outlier_mae or flag_low_r2)

        reasons = []
        if flag_low_cells:
            reasons.append(f"too few cells ({n_cells}<{min_cells})")
        if flag_low_age:
            reasons.append(f"poor age coverage ({n_ages} age groups, need {min_age_groups})")
        if flag_sparse_age:
            reasons.append(f"sparse age group ({sparse_detail}; need {min_cells_per_age})")
        if flag_outlier_mae:
            reasons.append(f"outlier MAE (z={mae_z:.1f})")
        if flag_low_r2:
            reasons.append(f"very low R2 ({r2:.3f})")

        results.append({
            'cell_type': ct,
            'n_cells': n_cells,
            'n_age_groups': n_ages,
            'min_cells_in_age': min_age_count,
            'r2': r2,
            'mae': mae,
            'mae_zscore': mae_z,
            'flag_low_cells': flag_low_cells,
            'flag_low_age_coverage': flag_low_age,
            'flag_sparse_age_group': flag_sparse_age,
            'flag_outlier_mae': flag_outlier_mae,
            'flag_low_r2': flag_low_r2,
            'technically_failed': failed,
            'reason': '; '.join(reasons) if reasons else 'PASS',
        })

    return pd.DataFrame(results)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval.

    Args:
        values: Array of values.
        n_boot: Number of bootstrap samples.
        ci: Confidence level.
        seed: Random seed.

    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    np.random.seed(seed)
    values = np.asarray(values)
    boot_means = np.array([
        np.mean(np.random.choice(values, len(values), replace=True))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lower = np.percentile(boot_means, 100 * alpha)
    upper = np.percentile(boot_means, 100 * (1 - alpha))
    return lower, upper
