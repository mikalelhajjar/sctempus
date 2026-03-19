"""
Statistical Utilities
=====================
Hypothesis testing, effect sizes, correlations, FDR correction, rate ratio stats.
"""

import numpy as np
from typing import Dict, Tuple
from scipy import stats
from statsmodels.stats.multitest import multipletests


def one_sample_ttest(values: np.ndarray, popmean: float = 1.0) -> dict:
    """
    One-sample t-test with effect size and interpretation.

    Args:
        values: Sample values.
        popmean: Hypothesized population mean.

    Returns:
        Dict with t_stat, p_value, cohen_d, mean, std, interpretation.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return {'t_stat': np.nan, 'p_value': np.nan, 'cohen_d': np.nan,
                'mean': np.nanmean(values), 'std': np.nan, 'interpretation': 'insufficient data'}

    t_stat, p_value = stats.ttest_1samp(values, popmean)
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1)
    d = (mean_val - popmean) / std_val if std_val > 0 else 0

    # Interpret effect size
    abs_d = abs(d)
    if abs_d < 0.2:
        interp = "negligible"
    elif abs_d < 0.5:
        interp = "small"
    elif abs_d < 0.8:
        interp = "medium"
    else:
        interp = "large"

    return {
        't_stat': t_stat, 'p_value': p_value, 'cohen_d': d,
        'mean': mean_val, 'std': std_val, 'n': n,
        'interpretation': f"{interp} effect (d={d:.3f})"
    }


def mann_whitney_test(group1: np.ndarray, group2: np.ndarray) -> dict:
    """
    Mann-Whitney U test for two independent groups.

    Args:
        group1, group2: Sample arrays.

    Returns:
        Dict with U_stat, p_value.
    """
    group1 = np.asarray(group1).flatten()
    group2 = np.asarray(group2).flatten()

    if len(group1) < 2 or len(group2) < 2:
        return {'U_stat': np.nan, 'p_value': np.nan}

    U, p = stats.mannwhitneyu(group1, group2, alternative='two-sided')
    return {'U_stat': U, 'p_value': p}


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Spearman rank correlation.

    Args:
        x, y: Arrays to correlate.

    Returns:
        Dict with rho, p_value.
    """
    x, y = np.asarray(x).flatten(), np.asarray(y).flatten()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return {'rho': np.nan, 'p_value': np.nan}
    rho, p = stats.spearmanr(x[mask], y[mask])
    return {'rho': rho, 'p_value': p}


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Pearson correlation.

    Args:
        x, y: Arrays to correlate.

    Returns:
        Dict with r, p_value.
    """
    x, y = np.asarray(x).flatten(), np.asarray(y).flatten()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return {'r': np.nan, 'p_value': np.nan}
    r, p = stats.pearsonr(x[mask], y[mask])
    return {'r': r, 'p_value': p}


def fdr_correction(p_values: np.ndarray, method: str = "fdr_bh") -> np.ndarray:
    """
    Multiple testing correction using Benjamini-Hochberg FDR.

    Args:
        p_values: Array of p-values.
        method: Correction method (default 'fdr_bh').

    Returns:
        Array of corrected p-values.
    """
    p_values = np.asarray(p_values)
    mask = np.isfinite(p_values)
    corrected = np.full_like(p_values, np.nan)
    if mask.sum() > 0:
        _, pvals_corr, _, _ = multipletests(p_values[mask], method=method)
        corrected[mask] = pvals_corr
    return corrected


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Cohen's d effect size for two independent groups.

    Args:
        group1, group2: Sample arrays.

    Returns:
        Cohen's d value.
    """
    g1, g2 = np.asarray(group1, dtype=float), np.asarray(group2, dtype=float)
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    var1, var2 = g1.var(ddof=1), g2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (g1.mean() - g2.mean()) / pooled_std


def compute_rate_ratio_stats(rate_ratios: np.ndarray) -> dict:
    """
    Comprehensive statistics for aging rate ratios.

    Args:
        rate_ratios: Array of rate ratios (>1 = late-predominant).

    Returns:
        Dict with mean, median, ci_lower, ci_upper, t_test results,
        cohen_d, pct_late_predominant, pct_early_predominant, pct_linear.
    """
    af = np.asarray(rate_ratios, dtype=float)
    af = af[np.isfinite(af)]

    if len(af) < 2:
        return {'mean': np.nan, 'median': np.nan, 'error': 'insufficient data'}

    # Basic stats
    mean_af = np.mean(af)
    median_af = np.median(af)

    # Bootstrap CI
    np.random.seed(42)
    boot = [np.mean(np.random.choice(af, len(af), replace=True)) for _ in range(1000)]
    ci_lower, ci_upper = np.percentile(boot, [2.5, 97.5])

    # T-test against 1.0
    ttest = one_sample_ttest(af, popmean=1.0)

    # Classification
    pct_late = 100 * np.mean(af > 1.3)
    pct_early = 100 * np.mean(af < 0.8)
    pct_linear = 100 * np.mean((af >= 0.8) & (af <= 1.3))

    return {
        'mean': mean_af,
        'median': median_af,
        'std': np.std(af, ddof=1),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        't_stat': ttest['t_stat'],
        'p_value': ttest['p_value'],
        'cohen_d': ttest['cohen_d'],
        'interpretation': ttest['interpretation'],
        'n': len(af),
        'pct_late_predominant': pct_late,
        'pct_early_predominant': pct_early,
        'pct_linear': pct_linear,
    }
