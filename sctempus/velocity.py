"""
Aging Velocity Analysis
========================
Quantify aging velocity per cell type, compute rate ratios,
gene-level kinetics, and gene x cell_type velocity matrices.
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse
from tqdm import tqdm

from sctempus.utils import data_utils, stats


def run_velocity_analysis(ctx):
    """Quantify aging velocity and compute rate ratios.

    Parameters
    ----------
    ctx : RunContext
        Pipeline context with paths and config.
    """
    config = ctx.config
    results_dir = ctx.results_dir
    vel_dir = os.path.join(results_dir, 'velocity')
    os.makedirs(vel_dir, exist_ok=True)

    vel_path = os.path.join(vel_dir, 'velocity_results.csv')
    if os.path.exists(vel_path):
        print(f"[Phase 7] Velocity results already exist: {vel_path}")
        return

    print("\n" + "=" * 60)
    print("PHASE 7: AGING VELOCITY ANALYSIS")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading data...")
    model_ready_path = ctx.get_model_ready_path()
    adata = data_utils.load_dataset(model_ready_path, "model-ready")

    if 'include_in_analysis' in adata.obs.columns:
        n_before = adata.n_obs
        adata = adata[adata.obs['include_in_analysis']].copy()
        print(f"  Filtered by include_in_analysis: {n_before} -> {adata.n_obs} cells")

    # Load top genes
    top_genes_path = os.path.join(results_dir, 'gene_programs', 'universal_genes_ranked.csv')
    if os.path.exists(top_genes_path):
        top_genes = pd.read_csv(top_genes_path)['gene'].head(50).tolist()
    else:
        gc_path = os.path.join(results_dir, 'gene_programs', 'gene_classification.csv')
        if os.path.exists(gc_path):
            gc = pd.read_csv(gc_path)
            top_genes = gc[gc['category'].isin(['Universal Driver', 'Cell-Type Driver'])].nlargest(50, 'mean_importance')['gene'].tolist()
        else:
            print("  ERROR: No gene ranking found. Run Phase 4 first.")
            return

    top_genes = [g for g in top_genes if g in adata.var_names]
    print(f"  Using {len(top_genes)} genes for velocity analysis")

    if len(top_genes) == 0:
        print("  ERROR: No valid genes found for velocity analysis")
        return

    # Exclude QC-failed
    failed_cts = data_utils.load_qc_failed_celltypes(results_dir)
    if failed_cts:
        adata = adata[~adata.obs['cell_type'].isin(failed_cts)].copy()
        print(f"  After QC filtering: {adata.n_obs} cells")

    ct_col = 'cell_type'
    age_col = 'age_months'

    ages = sorted(adata.obs[age_col].unique())
    unique_ct = sorted(adata.obs[ct_col].unique())
    print(f"  Age values: {ages}")
    print(f"  Cell types: {len(unique_ct)}")

    if len(ages) < 2:
        print("  ERROR: Need at least 2 age points for velocity")
        return

    min_cells_per_age = config.get('celltype_qc', {}).get('min_cells_per_age', 10)

    # Compute mean expression per cell type per age
    print("\n[2/5] Computing mean expression per cell type per age...")
    means = {}
    for ct in tqdm(unique_ct, desc="Cell types"):
        for age in ages:
            mask = (adata.obs[ct_col] == ct) & (adata.obs[age_col] == age)
            subset = adata[mask]
            if subset.n_obs < min_cells_per_age:
                continue
            X = subset[:, top_genes].X
            if sparse.issparse(X):
                X = X.toarray()
            means[(ct, age)] = np.mean(X, axis=0)

    # Compute velocities
    print("\n[3/5] Computing velocities...")
    velocity_results = []
    skipped_ct = []

    for ct in tqdm(unique_ct, desc="Velocity"):
        available_ages = [a for a in ages if (ct, a) in means]
        if len(available_ages) < 3:
            skipped_ct.append((ct, len(available_ages)))
            continue

        a1, a2 = available_ages[0], available_ages[1]
        change_early = np.mean(np.abs(means[(ct, a2)] - means[(ct, a1)]))
        vel_early = change_early / (a2 - a1) if a2 != a1 else 0

        a_prev, a_last = available_ages[-2], available_ages[-1]
        change_late = np.mean(np.abs(means[(ct, a_last)] - means[(ct, a_prev)]))
        vel_late = change_late / (a_last - a_prev) if a_last != a_prev else 0

        velocity_results.append({
            'cell_type': ct,
            'early_velocity': vel_early,
            'late_velocity': vel_late,
            'age_early': f"{available_ages[0]}->{available_ages[1]}",
            'age_late': f"{available_ages[-2]}->{available_ages[-1]}",
            'n_ages': len(available_ages)
        })

    if skipped_ct:
        print(f"\n  Skipped {len(skipped_ct)} cell type(s) with <3 usable ages")

    vel_df = pd.DataFrame(velocity_results)
    print(f"  Computed velocities for {len(vel_df)} cell types")

    # Rate ratios
    print("\n[4/5] Computing rate ratios...")
    vel_df['rate_ratio'] = np.where(
        vel_df['early_velocity'] > 0,
        vel_df['late_velocity'] / vel_df['early_velocity'],
        1.0
    )
    vel_df['classification'] = pd.cut(
        vel_df['rate_ratio'],
        bins=[-np.inf, 0.8, 1.3, np.inf],
        labels=['Early-predominant', 'Linear', 'Late-predominant']
    )

    af = vel_df['rate_ratio'].values
    af = af[np.isfinite(af)]
    rr_stats = stats.compute_rate_ratio_stats(af)

    print(f"\n  Rate Ratio Statistics:")
    print(f"    Mean: {rr_stats['mean']:.3f}")
    print(f"    p-value vs 1.0: {rr_stats.get('p_value', 1):.4f}")

    # Gene-level kinetics
    print("\n[5/5] Computing gene-level kinetics...")
    gene_kinetics = []
    valid_cts = [ct for ct in unique_ct if len([a for a in ages if (ct, a) in means]) >= 3]

    for gene_idx, gene in enumerate(tqdm(top_genes, desc="Gene kinetics")):
        gene_vels_early = []
        gene_vels_late = []

        for ct in valid_cts:
            available_ages = [a for a in ages if (ct, a) in means]
            a1, a2 = available_ages[0], available_ages[1]
            v_early = abs(means[(ct, a2)][gene_idx] - means[(ct, a1)][gene_idx]) / (a2 - a1) if a2 != a1 else 0
            gene_vels_early.append(v_early)

            a_prev, a_last = available_ages[-2], available_ages[-1]
            v_late = abs(means[(ct, a_last)][gene_idx] - means[(ct, a_prev)][gene_idx]) / (a_last - a_prev) if a_last != a_prev else 0
            gene_vels_late.append(v_late)

        mean_early = np.mean(gene_vels_early) if gene_vels_early else 0
        mean_late = np.mean(gene_vels_late) if gene_vels_late else 0
        rr = mean_late / mean_early if mean_early > 0 else 1.0

        gene_class = 'Late-predominant' if rr > 1.3 else ('Early-predominant' if rr < 0.8 else 'Linear')

        gene_kinetics.append({
            'gene': gene, 'early_velocity': mean_early, 'late_velocity': mean_late,
            'rate_ratio': rr, 'classification': gene_class
        })

    gene_kin_df = pd.DataFrame(gene_kinetics)

    # Gene x cell_type velocity matrices
    vel_abs_rows = []
    vel_early_rows = []
    vel_late_rows = []
    for gene_idx, gene in enumerate(top_genes):
        abs_row = {'gene': gene}
        early_row = {'gene': gene}
        late_row = {'gene': gene}
        for ct in valid_cts:
            available_ages = [a for a in ages if (ct, a) in means]
            a1, a2 = available_ages[0], available_ages[1]
            a_prev, a_last = available_ages[-2], available_ages[-1]
            v_early = (means[(ct, a2)][gene_idx] - means[(ct, a1)][gene_idx]) / (a2 - a1) if a2 != a1 else 0
            v_late = (means[(ct, a_last)][gene_idx] - means[(ct, a_prev)][gene_idx]) / (a_last - a_prev) if a_last != a_prev else 0
            abs_row[ct] = (abs(v_early) + abs(v_late)) / 2
            early_row[ct] = v_early
            late_row[ct] = v_late
        vel_abs_rows.append(abs_row)
        vel_early_rows.append(early_row)
        vel_late_rows.append(late_row)

    gene_ct_vel = pd.DataFrame(vel_abs_rows).set_index('gene')
    gene_ct_early = pd.DataFrame(vel_early_rows).set_index('gene')
    gene_ct_late = pd.DataFrame(vel_late_rows).set_index('gene')

    # Driver gene kinetics
    gc_path = os.path.join(results_dir, 'gene_programs', 'gene_classification.csv')
    if os.path.exists(gc_path):
        gc = pd.read_csv(gc_path)
        driver_kin = gene_kin_df.merge(
            gc[['gene', 'category', 'mean_importance']].rename(columns={'category': 'tier'}),
            on='gene', how='left'
        )
        driver_kin = driver_kin[driver_kin['tier'].isin(['Universal Driver', 'Cell-Type Driver'])]
        driver_kin = driver_kin.sort_values('mean_importance', ascending=False)
    else:
        driver_kin = gene_kin_df.copy()
        driver_kin['tier'] = 'Universal Driver'
        driver_kin['mean_importance'] = 0.0

    # Gene dynamics
    gene_dynamics = gene_kin_df.copy()
    gene_dynamics['overall_velocity'] = (gene_dynamics['early_velocity'] + gene_dynamics['late_velocity']) / 2
    if os.path.exists(gc_path):
        gc = pd.read_csv(gc_path)
        gene_dynamics = gene_dynamics.merge(
            gc[['gene', 'category', 'mean_importance']].rename(columns={'category': 'tier'}),
            on='gene', how='left'
        )
        gene_dynamics['tier'] = gene_dynamics['tier'].fillna('Non-Driver')
    gene_dynamics = gene_dynamics.sort_values('overall_velocity', ascending=False)

    # Save
    print("\n  Saving outputs...")
    vel_df.to_csv(vel_path, index=False)
    vel_df[['cell_type', 'rate_ratio', 'classification']].to_csv(
        os.path.join(vel_dir, 'rate_ratios.csv'), index=False)
    gene_kin_df.to_csv(os.path.join(vel_dir, 'gene_level_kinetics.csv'), index=False)
    gene_ct_vel.to_csv(os.path.join(vel_dir, 'gene_ct_velocity.csv'))
    gene_ct_early.to_csv(os.path.join(vel_dir, 'gene_ct_signed_early.csv'))
    gene_ct_late.to_csv(os.path.join(vel_dir, 'gene_ct_signed_late.csv'))
    driver_kin.to_csv(os.path.join(vel_dir, 'driver_gene_kinetics.csv'), index=False)
    gene_dynamics.to_csv(os.path.join(vel_dir, 'gene_dynamics.csv'), index=False)

    print("\n  Velocity analysis complete!")
    return vel_df, gene_kin_df, rr_stats
