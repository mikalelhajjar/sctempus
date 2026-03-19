"""
Cell-Cell Communication Analysis
==================================
Product-score communication framework: cross-reference driver genes with
ligand-receptor pairs, compute communication scores across cell types and
ages, measure communication velocity, and rank top communication axes.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import sparse, stats as sp_stats
from tqdm import tqdm

from sctempus.utils import data_utils, stats as stats_utils

MIN_CELLS = 10


# ── L-R Database ────────────────────────────────────────────────────────────

def load_lr_database(var_names=None, organism='mouse'):
    """Load ligand-receptor pairs. Try omnipath first, fallback to bundled CSV.

    Parameters
    ----------
    var_names : Index-like, optional
        Gene names for case-matching.
    organism : str
        Species for OmniPath query (default: 'mouse').

    Returns
    -------
    pd.DataFrame with columns [ligand, receptor].
    """
    lr_df = None

    try:
        from omnipath.interactions import import_intercell_network
        net = import_intercell_network(organism=organism)
        lr_df = net[['source_genesymbol', 'target_genesymbol']].copy()
        lr_df.columns = ['ligand', 'receptor']
        lr_df = lr_df.drop_duplicates()
        print(f"  Loaded {len(lr_df)} L-R pairs from OmniPath ({organism})")
    except Exception:
        pass

    if lr_df is None:
        # Look for bundled CSV in package data
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(pkg_dir, 'data', 'mouse_lr_pairs.csv')
        if os.path.exists(csv_path):
            lr_df = pd.read_csv(csv_path)
            print(f"  Loaded {len(lr_df)} L-R pairs from bundled CSV")
        else:
            print("  WARNING: No L-R database available. Install omnipath or provide mouse_lr_pairs.csv")
            return pd.DataFrame(columns=['ligand', 'receptor'])

    lr_df['ligand'] = lr_df['ligand'].str.strip()
    lr_df['receptor'] = lr_df['receptor'].str.strip()
    lr_df = lr_df.drop_duplicates().reset_index(drop=True)

    if var_names is not None:
        name_set = set(var_names)
        def _match(gene):
            if gene in name_set:
                return gene
            title = gene[0].upper() + gene[1:].lower() if len(gene) > 1 else gene.upper()
            if title in name_set:
                return title
            for n in name_set:
                if n.lower() == gene.lower():
                    return n
            return gene
        lr_df['ligand'] = lr_df['ligand'].apply(_match)
        lr_df['receptor'] = lr_df['receptor'].apply(_match)

    return lr_df


# ── Driver-LR Classification ───────────────────────────────────────────────

def classify_driver_lr(gc, lr_db):
    """Cross-reference driver genes against L-R database."""
    all_ligands = set(lr_db['ligand'])
    all_receptors = set(lr_db['receptor'])
    all_lr_genes = all_ligands | all_receptors

    records = []
    for _, row in gc.iterrows():
        gene = row['gene']
        is_lig = gene in all_ligands
        is_rec = gene in all_receptors
        if is_lig and is_rec:
            cat = 'Both'
        elif is_lig:
            cat = 'Ligand'
        elif is_rec:
            cat = 'Receptor'
        else:
            cat = 'Neither'

        partners = set()
        if is_lig:
            partners |= set(lr_db.loc[lr_db['ligand'] == gene, 'receptor'])
        if is_rec:
            partners |= set(lr_db.loc[lr_db['receptor'] == gene, 'ligand'])

        records.append({
            'gene': gene,
            'driver_category': row['category'],
            'lr_role': cat,
            'is_ligand': is_lig,
            'is_receptor': is_rec,
            'lr_partner_genes': ';'.join(sorted(partners)) if partners else '',
        })

    cls_df = pd.DataFrame(records)

    # Hypergeometric enrichment
    N = len(gc)
    n_lr_in_bg = len(all_lr_genes & set(gc['gene']))
    enrichment = {}

    for cat_name in ['Universal Driver', 'Cell-Type Driver']:
        cat_genes = set(gc.loc[gc['category'] == cat_name, 'gene'])
        k = len(cat_genes)
        x = len(cat_genes & all_lr_genes)
        K = n_lr_in_bg

        p_val = sp_stats.hypergeom.sf(x - 1, N, K, k) if x > 0 else 1.0
        expected = k * K / N if N > 0 else 0
        fold = x / expected if expected > 0 else float('inf')

        enrichment[cat_name] = {
            'n_genes': int(k), 'n_lr': int(x),
            'p_value': float(p_val), 'fold_enrichment': float(fold),
        }
        print(f"    {cat_name}: {x}/{k} are L-R genes (fold={fold:.2f}x, P={p_val:.2e})")

    return cls_df, enrichment


# ── Communication Scores ────────────────────────────────────────────────────

def compute_communication_scores(adata, lr_db, driver_genes, ct_col, age_col, cell_types=None):
    """Compute product-score communication for driver-related L-R pairs."""
    var_set = set(adata.var_names)
    mask = (lr_db['ligand'].isin(driver_genes) | lr_db['receptor'].isin(driver_genes))
    mask &= lr_db['ligand'].isin(var_set) & lr_db['receptor'].isin(var_set)
    driver_lr = lr_db[mask].drop_duplicates().reset_index(drop=True)
    print(f"    Driver-related L-R pairs in data: {len(driver_lr)}")

    if len(driver_lr) == 0:
        return pd.DataFrame(columns=['sender', 'receiver', 'age', 'ligand', 'receptor', 'score'])

    lr_genes = sorted(set(driver_lr['ligand']) | set(driver_lr['receptor']))
    gene_idx = {g: i for i, g in enumerate(lr_genes)}
    adata_gene_idx = [list(adata.var_names).index(g) for g in lr_genes]

    ages = sorted(adata.obs[age_col].unique())
    if cell_types is None:
        cell_types = sorted(adata.obs[ct_col].unique())

    print("    Computing mean expression per cell type per age...")
    means = {}
    for ct in cell_types:
        for age in ages:
            mask_cells = (adata.obs[ct_col] == ct) & (adata.obs[age_col] == age)
            n = mask_cells.sum()
            if n < MIN_CELLS:
                continue
            X = adata[mask_cells][:, adata_gene_idx].X
            if sparse.issparse(X):
                X = X.toarray()
            means[(ct, age)] = np.mean(X, axis=0)

    print("    Computing communication scores...")
    records = []
    for _, pair in driver_lr.iterrows():
        lig, rec = pair['ligand'], pair['receptor']
        li, ri = gene_idx[lig], gene_idx[rec]
        for age in ages:
            for sender in cell_types:
                if (sender, age) not in means:
                    continue
                lig_expr = means[(sender, age)][li]
                for receiver in cell_types:
                    if (receiver, age) not in means:
                        continue
                    rec_expr = means[(receiver, age)][ri]
                    score = float(lig_expr * rec_expr)
                    if score > 0:
                        records.append({
                            'sender': sender, 'receiver': receiver,
                            'age': age, 'ligand': lig, 'receptor': rec,
                            'score': score,
                        })

    return pd.DataFrame(records)


# ── Communication Matrices ──────────────────────────────────────────────────

def build_communication_matrices(scores_df, cell_types=None):
    """Aggregate scores to sender x receiver matrices per age."""
    if scores_df.empty:
        return {}

    if cell_types is None:
        cell_types = sorted(set(scores_df['sender']) | set(scores_df['receiver']))

    ages = sorted(scores_df['age'].unique())
    matrices = {}
    for age in ages:
        sub = scores_df[scores_df['age'] == age]
        agg = sub.groupby(['sender', 'receiver']).agg(
            mean_communication_score=('score', 'sum'),
            n_lr_pairs=('score', 'count'),
        ).reset_index()

        mat = agg.pivot_table(
            index='sender', columns='receiver',
            values='mean_communication_score', fill_value=0,
        )
        for ct in cell_types:
            if ct not in mat.index:
                mat.loc[ct] = 0
            if ct not in mat.columns:
                mat[ct] = 0
        mat = mat.reindex(index=cell_types, columns=cell_types, fill_value=0)
        matrices[age] = mat

    return matrices


# ── Communication Velocity ──────────────────────────────────────────────────

def compute_communication_velocity(comm_matrices, ages, cell_types=None):
    """Compute early/late communication velocity."""
    if len(ages) < 4:
        mid = len(ages) // 2
        early_ages = ages[:mid]
        late_ages = ages[mid:]
    else:
        early_ages = ages[:2]
        late_ages = ages[-2:]

    def _velocity(age_pair, matrices):
        a1, a2 = age_pair
        if a1 not in matrices or a2 not in matrices:
            return None
        dt = a2 - a1
        if dt == 0:
            return None
        return (matrices[a2] - matrices[a1]) / dt

    early_vel = _velocity(early_ages, comm_matrices)
    late_vel = _velocity(late_ages, comm_matrices)

    if early_vel is None or late_vel is None:
        return pd.DataFrame()

    if cell_types is None:
        cell_types = list(early_vel.index)

    records = []
    for sender in cell_types:
        for receiver in cell_types:
            ev = early_vel.loc[sender, receiver]
            lv = late_vel.loc[sender, receiver]

            if abs(ev) > 1e-10:
                rr = abs(lv) / abs(ev)
            else:
                rr = np.nan

            if np.isnan(rr):
                cls = 'undefined'
            elif rr < 0.8:
                cls = 'early-predominant'
            elif rr > 1.3:
                cls = 'late-predominant'
            else:
                cls = 'linear'

            records.append({
                'sender': sender, 'receiver': receiver,
                'early_velocity': float(ev),
                'late_velocity': float(lv),
                'rate_ratio': float(rr) if not np.isnan(rr) else np.nan,
                'classification': cls,
            })

    return pd.DataFrame(records)


# ── Rank Communication Axes ─────────────────────────────────────────────────

def rank_communication_axes(vel_df, scores_df):
    """Rank sender->receiver pairs by |late_velocity|."""
    if vel_df.empty or scores_df.empty:
        return pd.DataFrame()

    vel_df = vel_df.copy()
    vel_df['abs_late_velocity'] = vel_df['late_velocity'].abs()
    ranked = vel_df.sort_values('abs_late_velocity', ascending=False).head(20)

    records = []
    for _, row in ranked.iterrows():
        sender, receiver = row['sender'], row['receiver']
        pair_scores = scores_df[
            (scores_df['sender'] == sender) & (scores_df['receiver'] == receiver)
        ]
        if pair_scores.empty:
            lr_detail = ''
            total_score = 0
        else:
            top_pairs = (pair_scores.groupby(['ligand', 'receptor'])['score']
                         .sum().sort_values(ascending=False).head(5))
            lr_detail = '; '.join(f"{l}-{r}({s:.3f})" for (l, r), s in top_pairs.items())
            total_score = pair_scores['score'].sum()

        records.append({
            'rank': len(records) + 1,
            'sender': sender, 'receiver': receiver,
            'late_velocity': row['late_velocity'],
            'abs_late_velocity': row['abs_late_velocity'],
            'rate_ratio': row['rate_ratio'],
            'classification': row['classification'],
            'total_score': total_score,
            'top_lr_pairs': lr_detail,
        })

    return pd.DataFrame(records)


# ── Main Entry Point ────────────────────────────────────────────────────────

def run_cell_communication(ctx):
    """Run full cell-cell communication analysis."""
    config = ctx.config
    results_dir = ctx.results_dir
    out_dir = os.path.join(results_dir, 'cell_communication')
    os.makedirs(out_dir, exist_ok=True)

    mat_path = os.path.join(out_dir, 'communication_matrix.csv')
    if os.path.exists(mat_path):
        print(f"[Phase 8] Communication results already exist: {mat_path}")
        return

    print("\n" + "=" * 60)
    print("PHASE 8: CELL-CELL COMMUNICATION ANALYSIS")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading data...")
    model_ready_path = ctx.get_model_ready_path()
    adata = data_utils.load_dataset(model_ready_path, "model-ready")

    if 'include_in_analysis' in adata.obs.columns:
        adata = adata[adata.obs['include_in_analysis']].copy()

    failed_cts = data_utils.load_qc_failed_celltypes(results_dir)
    ct_col = 'cell_type'
    age_col = 'age_months'
    if failed_cts:
        adata = adata[~adata.obs[ct_col].isin(failed_cts)].copy()

    all_cell_types = sorted(adata.obs[ct_col].unique())
    ages = sorted(adata.obs[age_col].unique())
    print(f"  Ages: {ages}")
    print(f"  Cell types: {all_cell_types}")

    # Determine organism for OmniPath
    organism = ctx.organism
    omnipath_organism = 'mouse' if 'mus' in organism.lower() else (
        'human' if 'sapiens' in organism.lower() or 'homo' in organism.lower() else organism
    )

    # Load L-R database and classify drivers
    print("\n[2/5] Loading L-R database and classifying driver genes...")
    lr_db = load_lr_database(var_names=adata.var_names, organism=omnipath_organism)

    if lr_db.empty:
        print("  No L-R pairs available. Skipping communication analysis.")
        return

    gc_path = os.path.join(results_dir, 'gene_programs', 'gene_classification.csv')
    if not os.path.exists(gc_path):
        print("  ERROR: gene_classification.csv not found. Run Phase 4 first.")
        return

    gc = pd.read_csv(gc_path)
    driver_genes = set(gc.loc[gc['category'].isin(['Universal Driver', 'Cell-Type Driver']), 'gene'])
    print(f"  Driver genes: {len(driver_genes)}")

    cls_df, enrichment = classify_driver_lr(gc, lr_db)
    cls_df.to_csv(os.path.join(out_dir, 'driver_lr_classification.csv'), index=False)
    with open(os.path.join(out_dir, 'driver_lr_enrichment.json'), 'w') as f:
        json.dump(enrichment, f, indent=2)

    # Compute communication scores
    print("\n[3/5] Computing communication scores...")
    scores_df = compute_communication_scores(
        adata, lr_db, driver_genes, ct_col, age_col, cell_types=all_cell_types)
    print(f"  Total score records: {len(scores_df)}")

    if scores_df.empty:
        print("  No communication scores computed. Skipping remaining steps.")
        return

    # Build matrices
    print("\n[4/5] Building communication matrices...")
    comm_matrices = build_communication_matrices(scores_df, cell_types=all_cell_types)
    print(f"  Matrices for {len(comm_matrices)} ages")

    # Save long-form matrix
    mat_records = []
    for age, mat in comm_matrices.items():
        for sender in mat.index:
            for receiver in mat.columns:
                val = mat.loc[sender, receiver]
                if val > 0:
                    mat_records.append({
                        'sender': sender, 'receiver': receiver,
                        'age': age, 'mean_communication_score': val,
                    })
    pd.DataFrame(mat_records).to_csv(mat_path, index=False)

    # Communication velocity
    print("\n[5/5] Computing communication velocity...")
    vel_df = compute_communication_velocity(comm_matrices, ages, cell_types=all_cell_types)

    if not vel_df.empty:
        vel_df.to_csv(os.path.join(out_dir, 'communication_velocity.csv'), index=False)
        print(f"  Velocity entries: {len(vel_df)}")

    # Rank top axes
    top_axes = rank_communication_axes(vel_df, scores_df)
    if not top_axes.empty:
        top_axes.to_csv(os.path.join(out_dir, 'top_communication_axes.csv'), index=False)
        print(f"  Top axes saved ({len(top_axes)} entries)")
        for _, row in top_axes.head(5).iterrows():
            print(f"    #{row['rank']}: {row['sender']}->{row['receiver']} "
                  f"vel={row['late_velocity']:.4f} ({row['classification']})")

    print("\n  Cell communication analysis complete.")
