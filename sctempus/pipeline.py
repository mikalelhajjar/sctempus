"""
scTempus Pipeline — 8-phase single-cell transcriptomics analysis
=====================================================================
Phase 1: Data acquisition (download or validate h5ad)
Phase 2: Preprocessing (QC, downsample, HVG, normalize, PCA/UMAP)
Phase 3: Train hierarchical model (2-stage + baselines)
Phase 4: Gene importance + 3-tier classification
Phase 5: Ablation analysis (per-cell-type)
Phase 6: Multi-figure visualization suite
Phase 7: Aging velocity analysis
Phase 8: Cell-cell communication analysis
"""

import os
import gc
import json
import shutil
import warnings
import urllib.request
import re
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
from scipy import sparse
from scipy.stats import zscore
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from sctempus.utils import data_utils, preprocessing, evaluation, plotting
from sctempus.models import hierarchical_model, auto_regularization
from sctempus.models.train import (
    AgingDataset, collate_fn, train_stage1, train_stage2,
    evaluate_test_set, run_celltype_technical_qc,
)

MAX_CELLS_PER_TYPE = 5000


# =============================================================================
# AugmentedAgingDataset
# =============================================================================

class AugmentedAgingDataset(torch.utils.data.Dataset):
    """Wraps AgingDataset with noise, age jitter, and within-cell-type mixup."""

    def __init__(self, base_dataset, input_noise_std=0.05, age_jitter_std=1.0,
                 mixup_prob=0.3, mixup_alpha=0.4):
        self.base = base_dataset
        self.input_noise_std = input_noise_std
        self.age_jitter_std = age_jitter_std
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha
        self.X = base_dataset.X
        self.y = base_dataset.y
        self.cell_types = base_dataset.cell_types
        self.gene_names = base_dataset.gene_names
        self.datasets = base_dataset.datasets
        self._ct_indices = {}
        for i, ct in enumerate(base_dataset.cell_types):
            self._ct_indices.setdefault(ct, []).append(i)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y, ct = self.base[idx]
        if np.random.random() < self.mixup_prob:
            pool = self._ct_indices[ct]
            mix_idx = pool[np.random.randint(len(pool))]
            x2, y2, _ = self.base[mix_idx]
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            x = lam * x + (1 - lam) * x2
            y = lam * y + (1 - lam) * y2
        else:
            x = x + torch.randn_like(x) * self.input_noise_std
            y = y + torch.randn(1).item() * self.age_jitter_std
        return x, y, ct


# =============================================================================
# PHASE 1: Data Acquisition
# =============================================================================

def _download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        mb = downloaded / (1024 * 1024)
        print(f"\r  {pct:5.1f}%  ({mb:.1f} MB)", end='', flush=True)


def phase1_data(ctx):
    """Download or validate h5ad file."""
    h5ad_path = ctx.h5ad_path

    if os.path.exists(h5ad_path):
        adata = ad.read_h5ad(h5ad_path)
        print(f"[Phase 1] Data exists: {adata.shape}")
        if ctx.cell_type_column in adata.obs.columns:
            print(f"  Cell types ({ctx.cell_type_column}): {adata.obs[ctx.cell_type_column].nunique()}")
        if ctx.target_column in adata.obs.columns:
            print(f"  Target values ({ctx.target_column}): {sorted(adata.obs[ctx.target_column].dropna().unique())}")
        del adata
        gc.collect()
        return

    if not ctx.download_url:
        raise FileNotFoundError(
            f"h5ad file not found: {h5ad_path}\n"
            f"Provide a valid h5ad_path or set download_url in config."
        )

    print("\n" + "=" * 60)
    print("PHASE 1: Download Data")
    print("=" * 60)

    os.makedirs(os.path.dirname(h5ad_path) or '.', exist_ok=True)
    url = ctx.download_url
    print(f"  URL: {url}")

    try:
        import subprocess
        subprocess.run(
            ['wget', '-q', '--show-progress', '-O', h5ad_path, url],
            check=True, timeout=3600
        )
    except FileNotFoundError:
        try:
            urllib.request.urlretrieve(url, h5ad_path, reporthook=_download_progress)
            print()
        except Exception as e:
            raise RuntimeError(f"Download failed: {e}")
    except Exception as e:
        raise RuntimeError(f"Download failed: {e}")

    adata = ad.read_h5ad(h5ad_path)
    print(f"\n  Downloaded: {adata.shape}")
    del adata
    gc.collect()


# =============================================================================
# PHASE 2: Preprocessing
# =============================================================================

def phase2_preprocess(ctx):
    """QC, downsample, HVG selection, normalization, PCA/UMAP."""
    config = ctx.config
    model_ready_path = ctx.get_model_ready_path()

    if os.path.exists(model_ready_path):
        adata = ad.read_h5ad(model_ready_path)
        print(f"[Phase 2] Preprocessed data already exists: {adata.shape}")
        return

    print("\n" + "=" * 60)
    print("PHASE 2: Preprocessing")
    print("=" * 60)

    adata = ad.read_h5ad(ctx.h5ad_path)
    print(f"  Raw data: {adata.shape}")

    ct_col = ctx.cell_type_column
    target_col = ctx.target_column

    # --- Validate columns exist ---
    if ct_col not in adata.obs.columns:
        raise ValueError(
            f"Cell type column '{ct_col}' not found in .obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    if target_col not in adata.obs.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in .obs. "
            f"Available: {list(adata.obs.columns)}"
        )

    # --- Ensure cell_type and age_months columns for internal use ---
    if ct_col != 'cell_type':
        adata.obs['cell_type'] = adata.obs[ct_col]
    if target_col != 'age_months':
        # Parse target to numeric
        def _parse_target(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return np.nan
            s = str(val).strip()
            try:
                return float(s)
            except ValueError:
                pass
            m = re.match(r'(\d+(?:\.\d+)?)_?\w*', s)
            if m:
                return float(m.group(1))
            return np.nan
        adata.obs['age_months'] = adata.obs[target_col].map(_parse_target)
    else:
        adata.obs['age_months'] = pd.to_numeric(adata.obs['age_months'], errors='coerce')

    # Drop cells with missing target
    valid = ~adata.obs['age_months'].isna()
    n_drop = (~valid).sum()
    if n_drop > 0:
        print(f"  Dropped {n_drop} cells with missing target values")
        adata = adata[valid].copy()

    age_vals = sorted(adata.obs['age_months'].unique())
    print(f"  Target values: {age_vals}")

    # --- QC filtering ---
    print("\n[2.1] Quality control...")
    qc_cfg = config.get('qc', {})
    adata = preprocessing.run_qc(
        adata,
        min_genes=qc_cfg.get('min_genes', 200),
        max_genes=qc_cfg.get('max_genes', 6000),
        min_cells=qc_cfg.get('min_cells', 3),
        max_pct_mito=qc_cfg.get('max_pct_mito', 15)
    )
    print(f"  After QC: {adata.shape}")

    # --- Filter sparse cell types ---
    print("\n[2.2] Filtering sparse cell types...")
    adata, removed = data_utils.filter_celltypes_pretrain(
        adata, min_cells=30, min_age_groups=2, min_cells_per_age=10
    )
    if removed:
        print(f"  Removed: {removed}")
    print(f"  After filtering: {adata.shape}")

    # Mark sparse timepoints
    adata, sparse_info = data_utils.mark_sparse_timepoints(
        adata, min_cells_per_age=10
    )
    if sparse_info:
        print(f"  Sparse timepoints flagged: {len(sparse_info)}")

    # --- Downsample dominant cell types ---
    max_cpt = ctx.max_cells_per_type
    print(f"\n[2.3] Downsampling: cap each cell type at {max_cpt} cells...")
    keep_idx = []
    for ct in adata.obs['cell_type'].unique():
        ct_mask = adata.obs['cell_type'] == ct
        ct_idx = np.where(ct_mask)[0]
        if len(ct_idx) <= max_cpt:
            keep_idx.extend(ct_idx)
        else:
            ct_obs = adata.obs.iloc[ct_idx]
            n_ages = ct_obs['age_months'].nunique()
            per_age = max_cpt // n_ages
            sampled_positions = []
            for age_val, grp in ct_obs.groupby('age_months'):
                n_sample = min(len(grp), per_age)
                sampled_positions.extend(
                    grp.sample(n=n_sample, random_state=ctx.seed).index
                )
            obs_name_to_pos = {name: pos for pos, name in enumerate(adata.obs_names)}
            keep_idx.extend([obs_name_to_pos[name] for name in sampled_positions])
    n_before = adata.n_obs
    adata = adata[adata.obs_names[sorted(set(keep_idx))]].copy()
    print(f"  Downsampled: {n_before} -> {adata.n_obs} cells")

    # --- Summary ---
    print("\n  Cell counts per type:")
    for ct_name in sorted(adata.obs['cell_type'].unique()):
        n = (adata.obs['cell_type'] == ct_name).sum()
        print(f"    {ct_name}: {n}")

    # --- HVG selection ---
    print("\n[2.4] HVG selection...")
    n_hvg_target = config.get('n_hvg', 4000)
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg_target, flavor='seurat')
        print(f"  Used flavor='seurat'")
    except Exception as e1:
        print(f"  Seurat HVG failed ({e1}), trying cell_ranger...")
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg_target, flavor='cell_ranger')
            print(f"  Used flavor='cell_ranger'")
        except Exception as e2:
            print(f"  cell_ranger also failed ({e2}), using variance-based selection")
            if sparse.issparse(adata.X):
                var = np.array(adata.X.power(2).mean(axis=0) -
                               np.power(adata.X.mean(axis=0), 2)).flatten()
            else:
                var = np.var(adata.X, axis=0)
            top_idx = np.argsort(var)[::-1][:n_hvg_target]
            adata.var['highly_variable'] = False
            adata.var.iloc[top_idx, adata.var.columns.get_loc('highly_variable')] = True

    n_hvg = adata.var['highly_variable'].sum()
    print(f"  HVGs selected: {n_hvg}")

    # --- Normalize ---
    print("\n[2.5] Normalization...")
    if sparse.issparse(adata.X):
        x_max = adata.X.data.max() if adata.X.nnz > 0 else 0
    else:
        x_max = adata.X.max()
    if x_max < 50:
        print(f"  Data appears already log-normalized (max={x_max:.2f}), skipping normalization")
    else:
        adata = preprocessing.normalize_and_log(adata)

    # --- PCA + UMAP ---
    print("\n[2.6] Dimensionality reduction...")
    adata_hvg = adata[:, adata.var['highly_variable']].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, n_comps=50)
    sc.pp.neighbors(adata_hvg, n_neighbors=15, n_pcs=40)
    sc.tl.umap(adata_hvg)

    adata.obsm['X_pca'] = adata_hvg.obsm['X_pca']
    adata.obsm['X_umap'] = adata_hvg.obsm['X_umap']
    del adata_hvg
    gc.collect()

    # Save UMAP coords
    umap_df = pd.DataFrame(
        adata.obsm['X_umap'], columns=['UMAP1', 'UMAP2'],
        index=adata.obs_names
    )
    umap_df['cell_type'] = adata.obs['cell_type'].values
    umap_df['age_months'] = adata.obs['age_months'].values
    umap_df.to_csv(os.path.join(ctx.data_dir, 'umap_coords.csv'))

    # --- Dataset suitability assessment ---
    print("\n[2.7] Dataset suitability assessment...")
    suit_report = data_utils.assess_dataset_suitability(adata)
    data_utils.print_suitability_report(suit_report)
    suit_path = os.path.join(ctx.data_dir, 'suitability_report.json')
    data_utils.save_suitability_report(suit_report, suit_path)

    # --- Save ---
    print("\n[2.8] Saving preprocessed data...")
    adata.write_h5ad(model_ready_path)
    print(f"  Saved: {model_ready_path}")

    hvg_genes = list(adata.var_names[adata.var['highly_variable']])
    pd.DataFrame({'gene': hvg_genes}).to_csv(ctx.get_gene_list_path(), index=False)
    print(f"  Gene list: {len(hvg_genes)} genes")


# =============================================================================
# PHASE 3: Train scTempus
# =============================================================================

def _evaluate_flat_mode(model, test_dataset, config, device, save_dir):
    """Evaluate a flat-mode model."""
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION (FLAT MODE)")
    print("=" * 60)

    model.eval()
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config.get('batch_size', 256),
        collate_fn=collate_fn, num_workers=0
    )

    all_preds, all_true, all_ct = [], [], []
    with torch.no_grad():
        for X_b, y_b, ct_b in test_loader:
            X_b = X_b.to(device)
            flat_labels = ['_all'] * len(ct_b)
            preds = model(X_b, flat_labels)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(y_b.numpy())
            all_ct.extend(ct_b)

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    overall = evaluation.compute_regression_metrics(all_true, all_preds)
    print(f"\n  Overall Metrics (flat mode):")
    for k, v in overall.items():
        print(f"    {k}: {v:.4f}")

    per_ct = evaluation.compute_per_celltype_metrics(all_true, all_preds, all_ct)
    print(f"\n  Per-Cell-Type (shared head):")
    for _, row in per_ct.iterrows():
        print(f"    {row['cell_type']}: R2={row['r2']:.4f}, MAE={row['mae']:.2f}")

    perf_dir = os.path.join(save_dir, 'model_performance')
    os.makedirs(perf_dir, exist_ok=True)
    pd.DataFrame([overall]).to_csv(os.path.join(perf_dir, 'test_set_performance.csv'), index=False)
    per_ct.to_csv(os.path.join(perf_dir, 'per_celltype_performance.csv'), index=False)

    all_ds = test_dataset.datasets if test_dataset.datasets is not None else ['unknown'] * len(all_true)
    pred_df = pd.DataFrame({
        'true_age': all_true, 'predicted_age': all_preds,
        'cell_type': all_ct, 'dataset': all_ds,
        'residual': all_preds - all_true
    })
    pred_df.to_csv(os.path.join(perf_dir, 'test_predictions.csv'), index=False)

    return overall, per_ct, pred_df


def phase3_train(ctx):
    """Train hierarchical model."""
    config = ctx.config
    final_ckpt = os.path.join(ctx.checkpoint_dir, 'best_model_final.pth')

    if os.path.exists(final_ckpt):
        print(f"[Phase 3] Trained model already exists: {final_ckpt}")
        return

    print("\n" + "=" * 60)
    print("PHASE 3: Train scTempus")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    model_ready_path = ctx.get_model_ready_path()
    adata_full = ad.read_h5ad(model_ready_path)
    adata = adata_full

    if 'include_in_analysis' in adata.obs.columns:
        n_before = adata.n_obs
        adata = adata[adata.obs['include_in_analysis']].copy()
        print(f"  Filtered by include_in_analysis: {n_before} -> {adata.n_obs}")

    gene_list = pd.read_csv(ctx.get_gene_list_path())['gene'].tolist()

    X = preprocessing.prepare_for_model(adata, gene_list)
    cell_types_list = adata.obs['cell_type'].values.tolist()
    unique_ct = sorted(set(cell_types_list))

    print(f"  Genes: {len(gene_list)}, Cells: {X.shape[0]}, Cell types: {len(unique_ct)}")
    print(f"  Cell types: {unique_ct}")

    # Auto-scale architecture + regularization
    adapted_config = auto_regularization.compute_adaptive_params(adata, config)

    # Pre-training cell type quality assessment
    ct_qc_cfg = config.get('celltype_qc', {})
    quality = auto_regularization.assess_cell_type_quality(
        adata,
        min_ages=ct_qc_cfg.get('min_age_groups', 4),
        min_cells=ct_qc_cfg.get('min_cells', 100),
        min_cells_per_age=ct_qc_cfg.get('min_cells_per_age', 10),
    )
    training_mode = quality['mode']

    if training_mode == 'abort':
        print("\n  Pipeline aborted due to insufficient data quality.")
        mode_path = os.path.join(ctx.results_dir, 'model_performance', 'training_mode.json')
        os.makedirs(os.path.dirname(mode_path), exist_ok=True)
        with open(mode_path, 'w') as f:
            json.dump({
                'mode': 'abort',
                'reason': quality['reason'],
                'included_types': quality['included_types'],
                'excluded_types': quality['excluded_types'],
            }, f, indent=2)
        return

    if training_mode == 'focused':
        included = quality['included_types']
        n_before = adata.n_obs
        adata = adata[adata.obs['cell_type'].isin(included)].copy()
        print(f"  Focused mode: filtered {n_before} -> {adata.n_obs} cells "
              f"({len(included)} cell types)")
        adapted_config = auto_regularization.compute_adaptive_params(adata, config)
        X = preprocessing.prepare_for_model(adata, gene_list)
        cell_types_list = adata.obs['cell_type'].values.tolist()
        unique_ct = sorted(set(cell_types_list))

    # Cell type diversity check
    diversity = auto_regularization.assess_ct_diversity(adata)
    flat_mode = diversity['use_flat_mode']

    # Save training mode metadata
    mode_meta = {
        'mode': training_mode,
        'included_types': quality['included_types'],
        'excluded_types': quality['excluded_types'],
        'pass_rate': quality['pass_rate'],
        'flat_mode': flat_mode,
    }
    mode_path = os.path.join(ctx.results_dir, 'model_performance', 'training_mode.json')
    os.makedirs(os.path.dirname(mode_path), exist_ok=True)
    with open(mode_path, 'w') as f:
        json.dump(mode_meta, f, indent=2)

    # Stratified splits
    train_adata, val_adata, test_adata = data_utils.create_stratified_splits(
        adata,
        adapted_config['training']['train_split'],
        adapted_config['training']['val_split'],
        adapted_config['training']['test_split'],
        adapted_config.get('seed', ctx.seed)
    )

    train_ds_base = AgingDataset(
        preprocessing.prepare_for_model(train_adata, gene_list),
        train_adata.obs['age_months'].values,
        train_adata.obs['cell_type'].tolist(),
        gene_list
    )

    # Optional augmentation
    use_aug = adapted_config['training'].get('use_augmentation', False)
    aug_cfg = adapted_config['training'].get('augmentation', {})
    if use_aug:
        train_ds = AugmentedAgingDataset(
            train_ds_base,
            input_noise_std=aug_cfg.get('input_noise_std', 0.05),
            age_jitter_std=aug_cfg.get('age_jitter_std', 1.0),
            mixup_prob=aug_cfg.get('mixup_prob', 0.3),
            mixup_alpha=aug_cfg.get('mixup_alpha', 0.4),
        )
        print(f"  Training with augmentation")
    else:
        train_ds = train_ds_base
        print(f"  Training without augmentation")

    val_ds = AgingDataset(
        preprocessing.prepare_for_model(val_adata, gene_list),
        val_adata.obs['age_months'].values,
        val_adata.obs['cell_type'].tolist(),
        gene_list
    )
    test_ds = AgingDataset(
        preprocessing.prepare_for_model(test_adata, gene_list),
        test_adata.obs['age_months'].values,
        test_adata.obs['cell_type'].tolist(),
        gene_list
    )

    bs = adapted_config['training']['batch_size']
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=bs,
        collate_fn=collate_fn, num_workers=0
    )

    if flat_mode:
        model = hierarchical_model.HierarchicalAgingModel(
            input_dim=len(gene_list),
            encoder_hidden_dims=adapted_config['model']['hidden_dims'],
            head_hidden_dims=adapted_config['model']['head_dims'],
            encoder_dropout=adapted_config['model']['dropout_encoder'],
            head_dropout=adapted_config['model']['dropout_head'],
            cell_types=['_all']
        ).to(device)
        model.summary()

        flat_train_ds_base = AgingDataset(
            preprocessing.prepare_for_model(train_adata, gene_list),
            train_adata.obs['age_months'].values,
            ['_all'] * len(train_adata), gene_list
        )
        flat_train_ds = AugmentedAgingDataset(flat_train_ds_base, **{
            k: aug_cfg.get(k, v) for k, v in
            [('input_noise_std', 0.05), ('age_jitter_std', 1.0),
             ('mixup_prob', 0.3), ('mixup_alpha', 0.4)]
        }) if use_aug else flat_train_ds_base

        flat_val_ds = AgingDataset(
            preprocessing.prepare_for_model(val_adata, gene_list),
            val_adata.obs['age_months'].values,
            ['_all'] * len(val_adata), gene_list
        )

        flat_train_loader = torch.utils.data.DataLoader(
            flat_train_ds, batch_size=bs, shuffle=True,
            collate_fn=collate_fn, num_workers=0, drop_last=True
        )
        flat_val_loader = torch.utils.data.DataLoader(
            flat_val_ds, batch_size=bs,
            collate_fn=collate_fn, num_workers=0
        )

        model, history1 = train_stage1(
            model, flat_train_loader, flat_val_loader,
            adapted_config['training'], device, ctx.checkpoint_dir
        )
        history2 = {}

        stage1_path = os.path.join(ctx.checkpoint_dir, 'best_model_stage1.pth')
        shutil.copy2(stage1_path, final_ckpt)

        overall, per_ct, pred_df = _evaluate_flat_mode(
            model, test_ds, adapted_config['training'], device, ctx.results_dir
        )
    else:
        model = hierarchical_model.HierarchicalAgingModel(
            input_dim=len(gene_list),
            encoder_hidden_dims=adapted_config['model']['hidden_dims'],
            head_hidden_dims=adapted_config['model']['head_dims'],
            encoder_dropout=adapted_config['model']['dropout_encoder'],
            head_dropout=adapted_config['model']['dropout_head'],
            cell_types=unique_ct
        ).to(device)
        model.summary()

        model, history1 = train_stage1(
            model, train_loader, val_loader, adapted_config['training'], device, ctx.checkpoint_dir
        )
        model, history2 = train_stage2(
            model, train_ds, val_ds, adapted_config['training'], device, ctx.checkpoint_dir
        )
        overall, per_ct, pred_df = evaluate_test_set(
            model, test_ds, adapted_config['training'], device, ctx.results_dir
        )

    # Save training history
    full_history = {'stage1': history1, 'stage2': {k: v for k, v in history2.items()}}
    full_history['flat_mode'] = flat_mode
    with open(os.path.join(ctx.checkpoint_dir, 'training_history.json'), 'w') as f:
        json.dump(full_history, f, indent=2, default=str)

    # Baseline comparisons
    print("\n" + "-" * 60)
    print("  BASELINE MODEL COMPARISONS")
    print("-" * 60)

    X_train = preprocessing.prepare_for_model(train_adata, gene_list)
    y_train = train_adata.obs['age_months'].values.astype(np.float32)
    X_test = preprocessing.prepare_for_model(test_adata, gene_list)
    y_test = test_adata.obs['age_months'].values.astype(np.float32)
    ct_test = test_adata.obs['cell_type'].values.tolist()

    from sklearn.linear_model import Ridge, ElasticNet
    from sklearn.ensemble import RandomForestRegressor

    baselines = {
        'Ridge': Ridge(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000),
        'RandomForest': RandomForestRegressor(
            n_estimators=200, max_depth=15, n_jobs=-1,
            random_state=ctx.seed),
    }

    baseline_results = []
    for name, model_bl in baselines.items():
        print(f"\n  Training {name}...")
        model_bl.fit(X_train, y_train)
        bl_preds = model_bl.predict(X_test).astype(np.float32)
        bl_overall = evaluation.compute_regression_metrics(y_test, bl_preds)
        bl_per_ct = evaluation.compute_per_celltype_metrics(y_test, bl_preds, ct_test)
        print(f"    {name}: R2={bl_overall['r2']:.4f}  MAE={bl_overall['mae']:.4f}")
        baseline_results.append({'model': name, **{k: round(v, 6) for k, v in bl_overall.items()}})

        bl_per_ct.to_csv(os.path.join(
            ctx.results_dir, 'model_performance',
            f'per_celltype_performance_{name.lower()}.csv'), index=False)

    baseline_results.insert(0, {
        'model': 'scTempus',
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in overall.items()},
    })
    bl_df = pd.DataFrame(baseline_results)
    bl_df.to_csv(os.path.join(ctx.results_dir, 'model_performance', 'baseline_comparison.csv'), index=False)

    print(f"\n  {'Model':<16s} {'R2':>8s} {'MAE':>8s} {'RMSE':>8s}")
    print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8}")
    for _, row in bl_df.iterrows():
        marker = ' <--' if row['model'] == 'scTempus' else ''
        print(f"  {row['model']:<16s} {row['r2']:>8.4f} {row['mae']:>8.4f} "
              f"{row['rmse']:>8.4f}{marker}")

    # Cell type technical QC
    qc_df, failed_cts = run_celltype_technical_qc(
        per_ct, adata, ctx.results_dir, config=adapted_config
    )
    if failed_cts:
        print(f"\n  WARNING: {len(failed_cts)} cell types flagged: {failed_cts}")

    # Post-training diagnostics
    diagnostics = auto_regularization.diagnose_training_fit(history1, history2, overall, train_ds_base)

    # Classify cell types into reporting tiers
    tier_info = auto_regularization.classify_ct_tiers(per_ct)

    tier_path = os.path.join(ctx.results_dir, 'model_performance', 'ct_tiers.json')
    with open(tier_path, 'w') as f:
        json.dump({
            'tiers': tier_info['tiers'],
            'full_cts': tier_info['full_cts'],
            'partial_cts': tier_info['partial_cts'],
            'skip_cts': tier_info['skip_cts'],
            'any_signal': tier_info['any_signal'],
            'has_full': tier_info['has_full'],
        }, f, indent=2)

    auto_regularization.print_enhanced_results(
        per_ct, adata, flat_mode=flat_mode, tier_info=tier_info,
        training_mode=mode_meta
    )

    print(f"\n  Test R2: {overall.get('r2', 'N/A')}")
    print(f"  Training complete.")


# =============================================================================
# PHASE 4: Gene Programs
# =============================================================================

def _load_tier_info(ctx):
    tier_path = os.path.join(ctx.results_dir, 'model_performance', 'ct_tiers.json')
    if os.path.exists(tier_path):
        with open(tier_path) as f:
            return json.load(f)
    return None


def _load_training_mode(ctx):
    mode_path = os.path.join(ctx.results_dir, 'model_performance', 'training_mode.json')
    if os.path.exists(mode_path):
        with open(mode_path) as f:
            return json.load(f)
    return None


def phase4_gene_programs(ctx):
    """Gradient-based gene importance + 3-tier classification."""
    config = ctx.config
    cls_path = os.path.join(ctx.results_dir, 'gene_programs', 'gene_classification.csv')

    if os.path.exists(cls_path):
        df = pd.read_csv(cls_path)
        print(f"[Phase 4] Gene classification already exists: {len(df)} genes")
        return

    training_mode = _load_training_mode(ctx)
    if training_mode is not None and training_mode.get('mode') == 'abort':
        print(f"[Phase 4] SKIPPED -- training was aborted")
        return

    is_focused = training_mode is not None and training_mode.get('mode') == 'focused'
    tier_info = _load_tier_info(ctx)
    if tier_info is not None and not tier_info.get('any_signal', True):
        print(f"[Phase 4] SKIPPED -- no cell types with R2 > 0.1")
        return

    print("\n" + "=" * 60)
    print("PHASE 4: Feature Extraction + Gene Classification")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n[4.1] Loading model...")
    ckpt_path = os.path.join(ctx.checkpoint_dir, 'best_model_final.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = hierarchical_model.HierarchicalAgingModel(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print("[4.2] Loading data...")
    adata = ad.read_h5ad(ctx.get_model_ready_path())
    if 'include_in_analysis' in adata.obs.columns:
        adata = adata[adata.obs['include_in_analysis']].copy()

    gene_list = pd.read_csv(ctx.get_gene_list_path())['gene'].tolist()

    # Exclude QC-failed
    qc_path = os.path.join(ctx.results_dir, 'model_performance', 'celltype_technical_qc.csv')
    if os.path.exists(qc_path):
        qc_df = pd.read_csv(qc_path)
        failed_cts = qc_df[qc_df['technically_failed']]['cell_type'].tolist()
        if failed_cts:
            adata = adata[~adata.obs['cell_type'].isin(failed_cts)].copy()
            print(f"  Excluded QC-failed: {failed_cts}")

    X = preprocessing.prepare_for_model(adata, gene_list)
    cell_types_list = adata.obs['cell_type'].values.tolist()
    unique_ct = sorted(set(cell_types_list))
    print(f"  {len(gene_list)} genes, {len(unique_ct)} cell types, {X.shape[0]} cells")

    full_cts = set(tier_info.get('full_cts', unique_ct)) if tier_info else set(unique_ct)
    cts_for_per_ct = sorted(full_cts & set(unique_ct))

    # Universal ranking
    if is_focused:
        print(f"\n[4.3] Shared encoder gene programs -- SKIPPED (focused mode)")
    else:
        print("\n[4.3] Computing gradient-based importance (universal)...")
        np.random.seed(ctx.seed)
        n_cells = min(2000, X.shape[0])
        idx = np.random.choice(X.shape[0], n_cells, replace=False)
        X_sub = X[idx]
        ct_sub = [cell_types_list[i] for i in idx]

        all_gradients = np.zeros((n_cells, len(gene_list)))
        batch_size = 256

        for start in tqdm(range(0, n_cells, batch_size), desc="Universal gradients"):
            end = min(start + batch_size, n_cells)
            x_batch = torch.FloatTensor(X_sub[start:end]).to(device)
            x_batch.requires_grad_(True)
            preds = model(x_batch, ct_sub[start:end])
            preds.sum().backward()
            if x_batch.grad is not None:
                all_gradients[start:end] = x_batch.grad.detach().cpu().numpy()

        mean_abs_grad = np.mean(np.abs(all_gradients), axis=0)
        ranked_idx = np.argsort(mean_abs_grad)[::-1]
        ranked_genes = pd.DataFrame({
            'gene': [gene_list[i] for i in ranked_idx],
            'importance': mean_abs_grad[ranked_idx],
            'rank': range(1, len(gene_list) + 1)
        })
        ranked_genes.to_csv(
            os.path.join(ctx.results_dir, 'gene_programs', 'universal_genes_ranked.csv'),
            index=False)
        print(f"  Top 10 universal genes:")
        for _, row in ranked_genes.head(10).iterrows():
            print(f"    {row['rank']:3.0f}. {row['gene']:15s} importance={row['importance']:.6f}")

    # Per-cell-type importance
    print(f"\n[4.4] Computing per-cell-type importance...")
    importance_matrix = np.zeros((len(gene_list), len(unique_ct)))

    for ct_idx, ct in enumerate(tqdm(unique_ct, desc="Cell types")):
        ct_mask = [i for i, c in enumerate(cell_types_list) if c == ct]
        n_sample = min(500, len(ct_mask))
        if n_sample < 10:
            continue

        sample_idx = np.random.choice(ct_mask, n_sample, replace=False)
        X_ct = torch.FloatTensor(X[sample_idx]).to(device)
        X_ct.requires_grad_(True)

        preds = model.forward_single_type(X_ct, ct)
        preds.sum().backward()

        if X_ct.grad is not None:
            grads = X_ct.grad.detach().cpu().numpy()
            importance_matrix[:, ct_idx] = np.mean(np.abs(grads), axis=0)

    # Save raw importance
    imp_raw_df = pd.DataFrame(importance_matrix, index=gene_list, columns=unique_ct)
    imp_raw_df.to_csv(os.path.join(ctx.results_dir, 'gene_programs', 'gene_importance_raw.csv'))

    # Z-score normalize
    importance_raw = importance_matrix.copy()
    importance_matrix = zscore(importance_matrix, axis=0, nan_policy='omit')

    imp_df = pd.DataFrame(importance_matrix, index=gene_list, columns=unique_ct)
    imp_df.to_csv(os.path.join(ctx.results_dir, 'gene_programs', 'gene_importance_per_celltype.csv'))

    # 3-tier classification
    print("\n[4.5] Classifying genes (3-tier)...")
    cfg = config.get('gene_classification', {})
    mean_pct = cfg.get('universal_mean_percentile', 80)
    max_pct = cfg.get('driver_max_percentile', 80)
    spec_pct = cfg.get('driver_spec_percentile', 50)

    mean_imp = importance_matrix.mean(axis=1)
    max_imp = importance_matrix.max(axis=1)
    std_imp = importance_matrix.std(axis=1)
    cv_imp = np.where(mean_imp > 1e-10, std_imp / mean_imp, 999.0)
    specificity = max_imp / (mean_imp + 1e-10)
    max_ct_idx = importance_matrix.argmax(axis=1)
    max_ct_name = [unique_ct[i] if i < len(unique_ct) else 'Unknown' for i in max_ct_idx]

    def _tau(row):
        mx = np.max(row)
        if mx == 0:
            return 0.0
        x = row / mx
        return np.sum(1 - x) / (len(row) - 1)

    gene_tau = np.apply_along_axis(_tau, 1, importance_raw)

    mean_thresh = np.percentile(mean_imp, mean_pct)
    tau_median = np.median(gene_tau)
    max_thresh = np.percentile(max_imp, max_pct)
    tau_ctd_thresh = np.percentile(gene_tau, spec_pct)

    categories = []
    for i in range(len(gene_list)):
        m = mean_imp[i]
        mx = max_imp[i]
        tau = gene_tau[i]
        if m >= mean_thresh and tau < tau_median:
            categories.append('Universal Driver')
        elif mx >= max_thresh and tau >= tau_ctd_thresh:
            categories.append('Cell-Type Driver')
        else:
            categories.append('Non-Driver')

    classification_df = pd.DataFrame({
        'gene': gene_list,
        'category': categories,
        'mean_importance': mean_imp,
        'cv_importance': cv_imp,
        'max_importance': max_imp,
        'specificity': specificity,
        'tau': gene_tau,
        'max_celltype': max_ct_name,
    }).sort_values('mean_importance', ascending=False)

    classification_df.to_csv(cls_path, index=False)

    print(f"\n  Classification summary:")
    for cat in ['Universal Driver', 'Cell-Type Driver', 'Non-Driver']:
        n = (classification_df['category'] == cat).sum()
        pct = 100 * n / len(classification_df)
        print(f"    {cat:20s}: {n:4d} genes ({pct:.1f}%)")

    print("  Gene classification complete.")


# =============================================================================
# PHASE 5: Ablation Analysis
# =============================================================================

def phase5_ablation(ctx):
    """Progressive ablation of driver genes — per cell type."""
    config = ctx.config
    curve_path = os.path.join(ctx.results_dir, 'ablation', 'ablation_curve.csv')

    if os.path.exists(curve_path):
        print(f"[Phase 5] Ablation results already exist: {curve_path}")
        return

    training_mode = _load_training_mode(ctx)
    if training_mode is not None and training_mode.get('mode') == 'abort':
        print(f"[Phase 5] SKIPPED -- training was aborted")
        return

    tier_info = _load_tier_info(ctx)
    if tier_info is not None and not tier_info.get('any_signal', True):
        print(f"[Phase 5] SKIPPED -- no cell types with R2 > 0.1")
        return

    print("\n" + "=" * 60)
    print("PHASE 5: Ablation Analysis")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_path = os.path.join(ctx.checkpoint_dir, 'best_model_final.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = hierarchical_model.HierarchicalAgingModel(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    adata = ad.read_h5ad(ctx.get_model_ready_path())
    if 'include_in_analysis' in adata.obs.columns:
        adata = adata[adata.obs['include_in_analysis']].copy()

    # Exclude QC-failed
    qc_path = os.path.join(ctx.results_dir, 'model_performance', 'celltype_technical_qc.csv')
    if os.path.exists(qc_path):
        qc_df = pd.read_csv(qc_path)
        failed_cts = qc_df[qc_df['technically_failed']]['cell_type'].tolist()
        if failed_cts:
            adata = adata[~adata.obs['cell_type'].isin(failed_cts)].copy()

    gene_list = pd.read_csv(ctx.get_gene_list_path())['gene'].tolist()
    X = preprocessing.prepare_for_model(adata, gene_list).astype(np.float32)
    true_ages = adata.obs['age_months'].values.astype(np.float32)
    cell_types = adata.obs['cell_type'].values.tolist()
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}

    cls_df = pd.read_csv(os.path.join(ctx.results_dir, 'gene_programs', 'gene_classification.csv'))
    driver_genes = (cls_df[cls_df['category'].isin(['Universal Driver', 'Cell-Type Driver'])]
                    .sort_values('mean_importance', ascending=False)['gene'].tolist())
    top_genes = [g for g in driver_genes if g in gene_to_idx]
    n_drivers = len(top_genes)
    print(f"  Driver genes available: {n_drivers}")

    pct5 = max(1, int(round(n_drivers * 0.05)))
    pct10 = max(1, int(round(n_drivers * 0.10)))
    pct20 = max(1, int(round(n_drivers * 0.20)))
    N_STEPS = sorted(set([1, 5, 10, pct5, pct10, pct20]))
    print(f"  N steps: {N_STEPS}")

    def _r2(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def _mae(y_true, y_pred):
        return float(np.mean(np.abs(y_true - y_pred)))

    BATCH = 512
    def _predict(X_input):
        preds = []
        for i in range(0, len(X_input), BATCH):
            xb = torch.FloatTensor(X_input[i:i+BATCH]).to(device)
            cb = cell_types[i:i+BATCH]
            with torch.no_grad():
                out = model(xb, cb).cpu().numpy()
            preds.append(out)
        return np.concatenate(preds)

    baseline_preds = _predict(X)
    base_r2 = _r2(true_ages, baseline_preds)
    base_mae = _mae(true_ages, baseline_preds)
    print(f"  Baseline: R2={base_r2:.4f}, MAE={base_mae:.4f}")

    ct_array = np.array(cell_types)
    unique_cts = sorted(set(cell_types))
    base_ct = {}
    for ct in unique_cts:
        mask = ct_array == ct
        if mask.sum() < 3:
            continue
        base_ct[ct] = {'r2': _r2(true_ages[mask], baseline_preds[mask]),
                       'mae': _mae(true_ages[mask], baseline_preds[mask])}

    curve_rows = [{'n_removed': 0, 'overall_r2': base_r2, 'overall_mae': base_mae}]
    ct_rows = [{'n_removed': 0, 'cell_type': ct, 'r2': v['r2'], 'mae': v['mae'],
                'delta_r2': 0.0}
               for ct, v in base_ct.items()]

    for n in N_STEPS:
        genes_to_zero = top_genes[:n]
        idxs = [gene_to_idx[g] for g in genes_to_zero if g in gene_to_idx]
        if not idxs:
            continue

        X_abl = X.copy()
        X_abl[:, idxs] = 0.0

        abl_preds = _predict(X_abl)
        abl_r2 = _r2(true_ages, abl_preds)
        abl_mae = _mae(true_ages, abl_preds)
        print(f"  N={n:3d} removed: R2={abl_r2:.4f}  MAE={abl_mae:.4f}  "
              f"dR2={abl_r2 - base_r2:+.4f}")

        curve_rows.append({'n_removed': n, 'overall_r2': abl_r2, 'overall_mae': abl_mae})

        for ct in unique_cts:
            mask = ct_array == ct
            if mask.sum() < 3:
                continue
            r2_ct = _r2(true_ages[mask], abl_preds[mask])
            mae_ct = _mae(true_ages[mask], abl_preds[mask])
            ct_rows.append({
                'n_removed': n, 'cell_type': ct, 'r2': r2_ct,
                'mae': mae_ct, 'delta_r2': r2_ct - base_ct[ct]['r2'],
            })

    pd.DataFrame(curve_rows).to_csv(curve_path, index=False)
    pd.DataFrame(ct_rows).to_csv(
        os.path.join(ctx.results_dir, 'ablation', 'ablation_per_celltype.csv'), index=False)
    pd.DataFrame({'rank': range(1, len(top_genes) + 1), 'gene': top_genes}).to_csv(
        os.path.join(ctx.results_dir, 'ablation', 'ablated_gene_order.csv'), index=False)

    print("  Ablation complete.")


# =============================================================================
# PHASE 6: Visualization Suite
# =============================================================================

def _generate_colors(cell_types):
    """Generate distinct colors for cell types."""
    import matplotlib.cm as cm
    colors = {}
    n = max(len(cell_types), 3)
    cmap = cm.get_cmap('tab20', n)
    for i, ct in enumerate(sorted(cell_types)):
        colors[ct] = matplotlib.colors.to_hex(cmap(i % 20))
    return colors


def phase6_figures(ctx):
    """Generate multi-figure visualization suite."""
    config = ctx.config

    training_mode = _load_training_mode(ctx)
    if training_mode is not None and training_mode.get('mode') == 'abort':
        print(f"[Phase 6] SKIPPED -- training was aborted")
        return

    tier_info = _load_tier_info(ctx)
    if tier_info is not None and not tier_info.get('any_signal', True):
        print(f"[Phase 6] SKIPPED -- no cell types with R2 > 0.1")
        return

    print("\n" + "=" * 60)
    print("PHASE 6: Visualization Suite")
    print("=" * 60)

    plotting.setup_style(config.get('figures', {}))
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    target_unit = ctx.target_unit
    target_col_name = ctx.target_column

    # ── Figure 1: Model Overview (3x2 grid) ──
    _figure1_model_overview(ctx, target_unit, target_col_name)

    # ── Figure 2: Gene Programs (2x2 grid) ──
    _figure2_gene_programs(ctx)

    # ── Figure 3: Gene Importance Heatmap ──
    _figure3_heatmap(ctx)

    # ── Figure 4: Cell Communication (if Phase 8 ran) ──
    comm_dir = os.path.join(ctx.results_dir, 'cell_communication')
    if os.path.exists(os.path.join(comm_dir, 'communication_matrix.csv')):
        _figure4_communication(ctx)
    else:
        print("  Figure 4 (Communication): SKIPPED -- Phase 8 not run")

    # ── Figure 5: Aging Velocity (if Phase 7 ran) ──
    vel_dir = os.path.join(ctx.results_dir, 'velocity')
    if os.path.exists(os.path.join(vel_dir, 'velocity_results.csv')):
        _figure5_velocity(ctx)
    else:
        print("  Figure 5 (Velocity): SKIPPED -- Phase 7 not run")


def _figure1_model_overview(ctx, target_unit, target_col_name):
    """Figure 1: UMAP, predictions, R2 bars, cell counts, training curves, ablation."""
    print("  Figure 1: Model Overview...")
    fig, axes = plt.subplots(3, 2, figsize=(14, 18))

    # Panel A: UMAP
    umap_path = os.path.join(ctx.data_dir, 'umap_coords.csv')
    ax = axes[0, 0]
    if os.path.exists(umap_path):
        umap_df = pd.read_csv(umap_path, index_col=0)
        cell_types_unique = sorted(umap_df['cell_type'].unique())
        colors = _generate_colors(cell_types_unique)
        for ct in cell_types_unique:
            mask = umap_df['cell_type'] == ct
            ax.scatter(umap_df.loc[mask, 'UMAP1'], umap_df.loc[mask, 'UMAP2'],
                       c=colors.get(ct), s=4, alpha=0.5, label=ct, rasterized=True)
        ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2')
        ax.set_title('Cell types')
        ncol = 2 if len(cell_types_unique) > 8 else 1
        leg = ax.legend(fontsize=6, markerscale=3, loc='best', framealpha=0.8, ncol=ncol)
        for handle in leg.legend_handles:
            handle.set_alpha(1.0)
    else:
        ax.text(0.5, 0.5, 'No UMAP data', transform=ax.transAxes, ha='center')

    # Panel B: Predicted vs True
    ax = axes[0, 1]
    pred_path = os.path.join(ctx.results_dir, 'model_performance', 'test_predictions.csv')
    if os.path.exists(pred_path):
        pred_df = pd.read_csv(pred_path)
        from sklearn.metrics import r2_score
        r2_global = r2_score(pred_df['true_age'], pred_df['predicted_age'])

        if 'cell_type' in pred_df.columns:
            for ct in sorted(pred_df['cell_type'].unique()):
                ct_data = pred_df[pred_df['cell_type'] == ct]
                c = colors.get(ct, '#999') if 'colors' in dir() else '#377EB8'
                ax.scatter(ct_data['true_age'], ct_data['predicted_age'],
                           s=5, alpha=0.4, c=c, rasterized=True, edgecolors='none')
        else:
            ax.scatter(pred_df['true_age'], pred_df['predicted_age'],
                       s=3, alpha=0.3, c='#377EB8', rasterized=True)

        lims = [min(pred_df['true_age'].min(), pred_df['predicted_age'].min()) - 1,
                max(pred_df['true_age'].max(), pred_df['predicted_age'].max()) + 1]
        ax.plot(lims, lims, 'k--', lw=1, alpha=0.5)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(f'True {target_col_name} ({target_unit})')
        ax.set_ylabel(f'Predicted {target_col_name} ({target_unit})')
        ax.set_title('Prediction (test set)')
        ax.text(0.05, 0.95, f'R2 = {r2_global:.3f}',
                transform=ax.transAxes, fontsize=14, va='top', fontweight='bold')

    # Panel C: Per-cell-type R2 barplot
    ax = axes[1, 0]
    perf_path = os.path.join(ctx.results_dir, 'model_performance', 'per_celltype_performance.csv')
    if os.path.exists(perf_path):
        perf_df = pd.read_csv(perf_path).sort_values('r2', ascending=True)
        y = np.arange(len(perf_df))
        bar_colors = [colors.get(ct, '#999') for ct in perf_df['cell_type']] if 'colors' in dir() else '#377EB8'
        ax.barh(y, perf_df['r2'], color=bar_colors, height=0.7, edgecolor='black', linewidth=0.5)
        for i, (_, row) in enumerate(perf_df.iterrows()):
            ax.text(max(row['r2'] + 0.01, 0.01), i, f"{row['r2']:.3f}", va='center', fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(perf_df['cell_type'], fontsize=9)
        ax.set_xlabel('R2'); ax.set_title('Per-cell-type R2')
        ax.grid(axis='x', alpha=0.2)

    # Panel D: Cell count distribution
    ax = axes[1, 1]
    model_ready_path = ctx.get_model_ready_path()
    if os.path.exists(model_ready_path):
        adata_temp = ad.read_h5ad(model_ready_path)
        ct_counts = adata_temp.obs['cell_type'].value_counts().sort_values(ascending=True)
        y = np.arange(len(ct_counts))
        bar_colors = [colors.get(ct, '#999') for ct in ct_counts.index] if 'colors' in dir() else '#377EB8'
        ax.barh(y, ct_counts.values, color=bar_colors, height=0.7, edgecolor='black', linewidth=0.5)
        ax.set_yticks(y); ax.set_yticklabels(ct_counts.index, fontsize=9)
        ax.set_xlabel('Number of cells'); ax.set_title('Cell count distribution')
        ax.grid(axis='x', alpha=0.2)
        del adata_temp

    # Panel E: Training curves
    ax = axes[2, 0]
    history_path = os.path.join(ctx.checkpoint_dir, 'training_history.json')
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        s1 = history.get('stage1', {})
        if 'train_loss' in s1:
            epochs = range(1, len(s1['train_loss']) + 1)
            ax.plot(epochs, s1['train_loss'], 'b-', label='Train loss', alpha=0.8)
            ax.plot(epochs, s1['val_loss'], 'r-', label='Val loss', alpha=0.8)
            ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
            ax.set_title('Training curves (Stage 1)')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.2)

            # Add R2 on secondary axis
            if 'val_r2' in s1:
                ax2 = ax.twinx()
                ax2.plot(epochs, s1['val_r2'], 'g--', label='Val R2', alpha=0.7)
                ax2.set_ylabel('R2', color='green')
                ax2.legend(loc='center right', fontsize=9)

    # Panel F: Ablation curves
    ax = axes[2, 1]
    ct_abl_path = os.path.join(ctx.results_dir, 'ablation', 'ablation_per_celltype.csv')
    if os.path.exists(ct_abl_path):
        ct_abl = pd.read_csv(ct_abl_path)
        for ct in sorted(ct_abl['cell_type'].unique()):
            ct_data = ct_abl[ct_abl['cell_type'] == ct].sort_values('n_removed')
            color = colors.get(ct, '#999') if 'colors' in dir() else None
            ax.plot(ct_data['n_removed'], ct_data['r2'], 'o-',
                    label=ct, color=color, markersize=4, linewidth=1.2)
        ax.set_xlabel('Driver genes removed'); ax.set_ylabel('R2')
        ax.set_title('Per-cell-type ablation')
        ncol = 2 if ct_abl['cell_type'].nunique() > 6 else 1
        ax.legend(fontsize=6, loc='best', ncol=ncol)
        ax.axhline(y=0, color='grey', linestyle=':', alpha=0.5)
        ax.grid(alpha=0.3)

    for i, (ax, label) in enumerate(zip(axes.flat, 'ABCDEF')):
        ax.text(-0.1, 1.1, label, transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='top')

    fig.suptitle('scTempus Model Overview', fontsize=16, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig_path = os.path.join(ctx.figure_dir, 'figure1_model_overview.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    fig.savefig(fig_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {fig_path}")


def _figure2_gene_programs(ctx):
    """Figure 2: Driver genes, ownership, GO enrichment."""
    print("  Figure 2: Gene Programs...")
    gc_path = os.path.join(ctx.results_dir, 'gene_programs', 'gene_classification.csv')
    if not os.path.exists(gc_path):
        print("    SKIPPED -- gene_classification.csv not found")
        return

    gc = pd.read_csv(gc_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Panel A: Top 30 universal drivers (horizontal barplot)
    ax = axes[0, 0]
    universal = gc[gc['category'] == 'Universal Driver'].nlargest(30, 'mean_importance')
    if len(universal) > 0:
        universal = universal.sort_values('mean_importance', ascending=True)
        y = np.arange(len(universal))
        ax.barh(y, universal['mean_importance'], color='#1D9E75', height=0.7,
                edgecolor='black', linewidth=0.5)
        ax.set_yticks(y); ax.set_yticklabels(universal['gene'], fontsize=7, fontstyle='italic')
        ax.set_xlabel('Mean importance'); ax.set_title('Top universal driver genes')
        ax.grid(axis='x', alpha=0.2)

    # Panel B: Cell-type driver ownership
    ax = axes[0, 1]
    ct_drivers = gc[gc['category'] == 'Cell-Type Driver']
    if len(ct_drivers) > 0:
        counts = ct_drivers['max_celltype'].value_counts().sort_values(ascending=True)
        y = np.arange(len(counts))
        ax.barh(y, counts.values, color='#7F77DD', height=0.7,
                edgecolor='black', linewidth=0.5)
        ax.set_yticks(y); ax.set_yticklabels(counts.index, fontsize=9)
        ax.set_xlabel('Number of private driver genes')
        ax.set_title('Cell-type driver gene ownership')
        ax.grid(axis='x', alpha=0.2)

    # Panel C: GO enrichment of universal drivers
    ax = axes[1, 0]
    try:
        from gprofiler import GProfiler
        top_univ = gc[gc['category'] == 'Universal Driver'].nlargest(50, 'mean_importance')['gene'].tolist()
        gp = GProfiler(return_dataframe=True)
        result = gp.profile(organism=ctx.organism, query=top_univ,
                           sources=['GO:BP'], significance_threshold_method='fdr')
        if len(result) > 0:
            result = result.head(12).copy()
            go_df = pd.DataFrame({
                'term': result['name'],
                'neg_log10_padj': -np.log10(result['p_value'].clip(1e-30)),
                'gene_ratio': result['intersection_size'] / result['query_size'],
                'count': result['intersection_size'],
            }).sort_values('neg_log10_padj', ascending=True)

            from matplotlib.colors import LinearSegmentedColormap
            scatter = ax.scatter(go_df['gene_ratio'], range(len(go_df)),
                                 c=go_df['neg_log10_padj'], s=go_df['count'] * 15,
                                 cmap=LinearSegmentedColormap.from_list('go', ['#FDAE61', '#D73027']),
                                 edgecolors='black', linewidth=0.3, zorder=3)
            ax.set_yticks(range(len(go_df)))
            ax.set_yticklabels(go_df['term'], fontsize=8)
            ax.set_xlabel('Gene ratio')
            ax.set_title('GO enrichment (universal drivers)')
            fig.colorbar(scatter, ax=ax, shrink=0.7, pad=0.02).set_label('$-\\log_{10}(p_{adj})$')
        else:
            ax.text(0.5, 0.5, 'No GO terms found', transform=ax.transAxes, ha='center')
    except Exception as e:
        ax.text(0.5, 0.5, f'GO enrichment unavailable\n({type(e).__name__})',
                transform=ax.transAxes, ha='center', va='center', fontsize=10)
        print(f"    GO enrichment skipped: {e}")

    # Panel D: Per-cell-type GO enrichment (top 4 cell types)
    ax = axes[1, 1]
    try:
        from gprofiler import GProfiler
        if len(ct_drivers) > 0:
            top_cts = ct_drivers['max_celltype'].value_counts().head(4).index.tolist()
            all_go = []
            gp = GProfiler(return_dataframe=True)
            for ct in top_cts:
                ct_genes = ct_drivers[ct_drivers['max_celltype'] == ct].nlargest(30, 'mean_importance')['gene'].tolist()
                result = gp.profile(organism=ctx.organism, query=ct_genes,
                                   sources=['GO:BP'], significance_threshold_method='fdr')
                if len(result) >= 2:
                    for _, row in result.head(3).iterrows():
                        all_go.append({
                            'cell_type': ct,
                            'term': row['name'][:40],
                            'neg_log10_padj': min(-np.log10(max(row['p_value'], 1e-30)), 15),
                        })
            if all_go:
                go_ct_df = pd.DataFrame(all_go)
                y_labels = [f"{r['cell_type']}: {r['term']}" for _, r in go_ct_df.iterrows()]
                ax.barh(range(len(go_ct_df)), go_ct_df['neg_log10_padj'],
                        color='#7F77DD', height=0.6, edgecolor='black', linewidth=0.5)
                ax.set_yticks(range(len(go_ct_df)))
                ax.set_yticklabels(y_labels, fontsize=7)
                ax.set_xlabel('$-\\log_{10}(p_{adj})$')
                ax.set_title('Per-cell-type GO enrichment')
            else:
                ax.text(0.5, 0.5, 'No per-CT GO terms', transform=ax.transAxes, ha='center')
        else:
            ax.text(0.5, 0.5, 'No cell-type drivers', transform=ax.transAxes, ha='center')
    except Exception as e:
        ax.text(0.5, 0.5, f'GO enrichment unavailable\n({type(e).__name__})',
                transform=ax.transAxes, ha='center', va='center', fontsize=10)
        print(f"    Per-CT GO enrichment skipped: {e}")

    for i, (ax, label) in enumerate(zip(axes.flat, 'ABCD')):
        ax.text(-0.1, 1.1, label, transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='top')

    fig.suptitle('Gene Programs', fontsize=16, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig_path = os.path.join(ctx.figure_dir, 'figure2_gene_programs.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    fig.savefig(fig_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {fig_path}")


def _figure3_heatmap(ctx):
    """Figure 3: Gene importance heatmap."""
    print("  Figure 3: Gene Importance Heatmap...")
    imp_path = os.path.join(ctx.results_dir, 'gene_programs', 'gene_importance_per_celltype.csv')
    gc_path = os.path.join(ctx.results_dir, 'gene_programs', 'gene_classification.csv')
    if not os.path.exists(imp_path) or not os.path.exists(gc_path):
        print("    SKIPPED -- data not found")
        return

    imp = pd.read_csv(imp_path, index_col=0)
    gc = pd.read_csv(gc_path)

    top_genes = gc[gc['category'].isin(['Universal Driver', 'Cell-Type Driver'])].nlargest(50, 'mean_importance')['gene'].tolist()
    top_genes = [g for g in top_genes if g in imp.index]

    if len(top_genes) < 5:
        print("    SKIPPED -- too few driver genes")
        return

    mat = imp.loc[top_genes]

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(max(8, len(mat.columns) * 0.6), max(10, len(top_genes) * 0.3)))
    sns.heatmap(mat, cmap='RdYlBu_r', center=0, ax=ax,
                xticklabels=True, yticklabels=True,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Z-scored importance', 'shrink': 0.7})
    ax.set_xlabel('Cell type'); ax.set_ylabel('Gene')
    ax.set_title('Gene importance across cell types (top 50 drivers)')
    ax.tick_params(axis='y', labelsize=7)
    ax.tick_params(axis='x', labelsize=8, rotation=45)

    fig.tight_layout()
    fig_path = os.path.join(ctx.figure_dir, 'figure3_gene_heatmap.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    fig.savefig(fig_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {fig_path}")


def _figure4_communication(ctx):
    """Figure 4: Cell Communication (2x2 grid)."""
    print("  Figure 4: Cell Communication...")
    comm_dir = os.path.join(ctx.results_dir, 'cell_communication')

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    import seaborn as sns

    # Panel A: Communication heatmap (aggregated)
    ax = axes[0, 0]
    mat_path = os.path.join(comm_dir, 'communication_matrix.csv')
    if os.path.exists(mat_path):
        mat_df = pd.read_csv(mat_path)
        agg = mat_df.groupby(['sender', 'receiver'])['mean_communication_score'].sum().reset_index()
        pivot = agg.pivot_table(index='sender', columns='receiver',
                                values='mean_communication_score', fill_value=0)
        sns.heatmap(pivot, cmap='YlOrRd', ax=ax, linewidths=0.5,
                    cbar_kws={'label': 'Communication score'})
        ax.set_title('Communication heatmap (all ages)')
        ax.tick_params(axis='x', rotation=45, labelsize=7)
        ax.tick_params(axis='y', rotation=0, labelsize=7)

    # Panel B: Communication velocity heatmap
    ax = axes[0, 1]
    vel_path = os.path.join(comm_dir, 'communication_velocity.csv')
    if os.path.exists(vel_path):
        vel_df = pd.read_csv(vel_path)
        pivot_vel = vel_df.pivot_table(index='sender', columns='receiver',
                                       values='late_velocity', fill_value=0)
        sns.heatmap(pivot_vel, cmap='RdBu_r', center=0, ax=ax, linewidths=0.5,
                    cbar_kws={'label': 'Late velocity'})
        ax.set_title('Communication velocity')
        ax.tick_params(axis='x', rotation=45, labelsize=7)
        ax.tick_params(axis='y', rotation=0, labelsize=7)

    # Panel C: Top communication axes barplot
    ax = axes[1, 0]
    top_path = os.path.join(comm_dir, 'top_communication_axes.csv')
    if os.path.exists(top_path):
        top_axes = pd.read_csv(top_path).head(10)
        if len(top_axes) > 0:
            labels = [f"{r['sender']}->{r['receiver']}" for _, r in top_axes.iterrows()]
            y = np.arange(len(top_axes))
            colors_bar = ['#E24B4A' if v > 0 else '#377EB8'
                          for v in top_axes['late_velocity']]
            ax.barh(y, top_axes['abs_late_velocity'], color=colors_bar, height=0.6,
                    edgecolor='black', linewidth=0.5)
            ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel('|Late velocity|')
            ax.set_title('Top communication axes')

    # Panel D: Driver gene L-R enrichment
    ax = axes[1, 1]
    lr_path = os.path.join(comm_dir, 'driver_lr_classification.csv')
    if os.path.exists(lr_path):
        lr_df = pd.read_csv(lr_path)
        role_counts = lr_df['lr_role'].value_counts()
        role_colors = {'Ligand': '#E24B4A', 'Receptor': '#377EB8', 'Both': '#7F77DD', 'Neither': '#BFBFBF'}
        ax.bar(range(len(role_counts)), role_counts.values,
               color=[role_colors.get(r, '#999') for r in role_counts.index],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(role_counts)))
        ax.set_xticklabels(role_counts.index, fontsize=10)
        ax.set_ylabel('Number of driver genes')
        ax.set_title('Driver gene L-R roles')

    for i, (ax, label) in enumerate(zip(axes.flat, 'ABCD')):
        ax.text(-0.1, 1.1, label, transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='top')

    fig.suptitle('Cell-Cell Communication', fontsize=16, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig_path = os.path.join(ctx.figure_dir, 'figure4_communication.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    fig.savefig(fig_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {fig_path}")


def _figure5_velocity(ctx):
    """Figure 5: Aging Velocity (2x2 grid)."""
    print("  Figure 5: Aging Velocity...")
    vel_dir = os.path.join(ctx.results_dir, 'velocity')

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    import seaborn as sns

    # Panel A: Early vs late velocity per cell type
    ax = axes[0, 0]
    vel_path = os.path.join(vel_dir, 'velocity_results.csv')
    if os.path.exists(vel_path):
        vel_df = pd.read_csv(vel_path)
        vel_mat = vel_df.set_index('cell_type')[['early_velocity', 'late_velocity']]
        sns.heatmap(vel_mat, cmap='YlOrRd', ax=ax, annot=True, fmt='.4f',
                    linewidths=0.5, cbar_kws={'label': 'Velocity'})
        ax.set_title('Early vs Late velocity')
        ax.tick_params(axis='y', rotation=0, labelsize=8)

    # Panel B: Rate ratio barplot
    ax = axes[0, 1]
    if os.path.exists(vel_path):
        vel_df = pd.read_csv(vel_path)
        if 'rate_ratio' in vel_df.columns and 'classification' in vel_df.columns:
            vel_df = vel_df.sort_values('rate_ratio', ascending=True)
            y = np.arange(len(vel_df))
            cls_colors = {'Early-predominant': '#377EB8', 'Linear': '#999999',
                          'Late-predominant': '#E24B4A'}
            bar_colors = [cls_colors.get(c, '#999') for c in vel_df['classification']]
            ax.barh(y, vel_df['rate_ratio'], color=bar_colors, height=0.6,
                    edgecolor='black', linewidth=0.5)
            ax.set_yticks(y); ax.set_yticklabels(vel_df['cell_type'], fontsize=9)
            ax.axvline(x=1.0, color='black', linestyle='--', alpha=0.5)
            ax.axvline(x=0.8, color='grey', linestyle=':', alpha=0.3)
            ax.axvline(x=1.3, color='grey', linestyle=':', alpha=0.3)
            ax.set_xlabel('Rate ratio (late/early)')
            ax.set_title('Velocity rate ratio per cell type')

    # Panel C: Gene velocity tornado plot
    ax = axes[1, 0]
    kin_path = os.path.join(vel_dir, 'driver_gene_kinetics.csv')
    if os.path.exists(kin_path):
        kin_df = pd.read_csv(kin_path)
        early_genes = kin_df.nsmallest(15, 'rate_ratio')
        late_genes = kin_df.nlargest(15, 'rate_ratio')
        tornado = pd.concat([early_genes, late_genes]).drop_duplicates('gene')
        tornado = tornado.sort_values('rate_ratio', ascending=True)
        y = np.arange(len(tornado))
        bar_colors = ['#377EB8' if rr < 1 else '#E24B4A' for rr in tornado['rate_ratio']]
        ax.barh(y, tornado['rate_ratio'] - 1, left=1, color=bar_colors, height=0.6,
                edgecolor='black', linewidth=0.3)
        ax.set_yticks(y); ax.set_yticklabels(tornado['gene'], fontsize=7, fontstyle='italic')
        ax.axvline(x=1.0, color='black', linestyle='-', alpha=0.5)
        ax.set_xlabel('Rate ratio')
        ax.set_title('Gene velocity (early vs late genes)')

    # Panel D: Gene x cell type velocity heatmap
    ax = axes[1, 1]
    gene_vel_path = os.path.join(vel_dir, 'gene_ct_velocity.csv')
    if os.path.exists(gene_vel_path):
        gene_vel = pd.read_csv(gene_vel_path, index_col=0)
        top30 = gene_vel.head(30)
        if len(top30) > 0:
            sns.heatmap(top30, cmap='YlOrRd', ax=ax, linewidths=0.3,
                        cbar_kws={'label': 'Mean velocity'})
            ax.set_title('Gene x cell type velocity (top 30)')
            ax.tick_params(axis='y', labelsize=7)
            ax.tick_params(axis='x', rotation=45, labelsize=7)

    for i, (ax, label) in enumerate(zip(axes.flat, 'ABCD')):
        ax.text(-0.1, 1.1, label, transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='top')

    fig.suptitle('Aging Velocity Analysis', fontsize=16, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig_path = os.path.join(ctx.figure_dir, 'figure5_velocity.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    fig.savefig(fig_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {fig_path}")


# =============================================================================
# MAIN: run_pipeline
# =============================================================================

def run_pipeline(ctx, phases=None):
    """Run the scTempus pipeline.

    Parameters
    ----------
    ctx : RunContext
        Pipeline configuration and paths.
    phases : list of int, optional
        Specific phases to run (1-8). Default: all phases.
    """
    all_phases = phases or [1, 2, 3, 4, 5, 6, 7, 8]

    print("=" * 60)
    print("scTempus Pipeline")
    print("=" * 60)
    print(f"  Config:     {ctx.config_path}")
    print(f"  Output:     {ctx.output_dir}")
    print(f"  Target:     {ctx.target_column} ({ctx.target_unit})")
    print(f"  Cell types: {ctx.cell_type_column}")
    print(f"  Phases:     {all_phases}")

    ctx.ensure_dirs()

    if 1 in all_phases:
        phase1_data(ctx)
    if 2 in all_phases:
        phase2_preprocess(ctx)
    if 3 in all_phases:
        phase3_train(ctx)
    if 4 in all_phases:
        phase4_gene_programs(ctx)
    if 5 in all_phases:
        phase5_ablation(ctx)
    if 7 in all_phases:
        from sctempus.velocity import run_velocity_analysis
        run_velocity_analysis(ctx)
    if 8 in all_phases:
        from sctempus.cell_communication import run_cell_communication
        run_cell_communication(ctx)
    if 6 in all_phases:
        phase6_figures(ctx)

    print("\n" + "=" * 60)
    print("scTempus PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n  Outputs:")
    print(f"    Data:        {ctx.data_dir}/")
    print(f"    Checkpoints: {ctx.checkpoint_dir}/")
    print(f"    Results:     {ctx.results_dir}/")
    print(f"    Figures:     {ctx.figure_dir}/")
