"""
Preprocessing Utilities
=======================
Standard single-cell preprocessing: QC, normalization, HVG selection.
Designed for multi-dataset integration pipeline.
"""

import numpy as np
import scanpy as sc
import anndata as ad
from typing import Optional, List
from scipy import sparse


def run_qc(adata: ad.AnnData, min_genes: int = 200, max_genes: int = 6000,
           min_cells: int = 3, max_pct_mito: float = 15.0) -> ad.AnnData:
    """Standard QC filtering with upper gene count bound."""
    print("[QC] Running quality control...")
    n_before = adata.n_obs

    # Mitochondrial genes
    adata.var['mt'] = adata.var_names.str.startswith(('mt-', 'MT-'))
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None,
                                log1p=False, inplace=True)

    # Filter cells by min genes
    sc.pp.filter_cells(adata, min_genes=min_genes)
    print(f"  After min_genes={min_genes}: {adata.n_obs} cells")

    # Filter cells by max genes
    adata = adata[adata.obs['n_genes_by_counts'] <= max_genes].copy()
    print(f"  After max_genes={max_genes}: {adata.n_obs} cells")

    # Filter genes by min cells
    sc.pp.filter_genes(adata, min_cells=min_cells)
    print(f"  After min_cells={min_cells}: {adata.n_vars} genes")

    # Mito filter
    if 'pct_counts_mt' in adata.obs.columns:
        mito_mask = adata.obs['pct_counts_mt'] < max_pct_mito
        adata = adata[mito_mask].copy()
        print(f"  After mito<{max_pct_mito}%: {adata.n_obs} cells")

    n_removed = n_before - adata.n_obs
    print(f"  QC complete: removed {n_removed} cells "
          f"({100 * n_removed / max(n_before, 1):.1f}%)")
    return adata


def normalize_and_log(adata: ad.AnnData,
                      target_sum: float = 1e4) -> ad.AnnData:
    """Library-size normalization and log1p transform."""
    print("[Preproc] Normalizing and log-transforming...")
    adata.raw = adata
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    print(f"  Normalized to {target_sum:.0f} counts/cell, log1p applied")
    return adata


def select_hvg(adata: ad.AnnData, n_top_genes: int = 4000,
               flavor: str = "seurat_v3",
               batch_key: Optional[str] = None) -> ad.AnnData:
    """Select highly variable genes, optionally batch-aware."""
    print(f"[Preproc] Selecting {n_top_genes} HVGs (flavor={flavor}"
          f"{f', batch_key={batch_key}' if batch_key else ''})...")

    kwargs = dict(n_top_genes=n_top_genes)
    if batch_key and batch_key in adata.obs.columns:
        kwargs['batch_key'] = batch_key

    try:
        if flavor == "seurat_v3":
            sc.pp.highly_variable_genes(adata, flavor=flavor, **kwargs)
        else:
            sc.pp.highly_variable_genes(adata, flavor=flavor, **kwargs)
    except Exception as e:
        print(f"  WARNING: {flavor} failed ({e}), falling back to 'seurat'")
        sc.pp.highly_variable_genes(
            adata, n_top_genes=min(n_top_genes, adata.n_vars),
            flavor="seurat"
        )

    n_hvg = adata.var['highly_variable'].sum()
    print(f"  Selected {n_hvg} highly variable genes")
    return adata


def remove_mito_genes(adata: ad.AnnData) -> ad.AnnData:
    """Remove mitochondrial genes from the dataset."""
    mito_mask = adata.var_names.str.startswith(('mt-', 'MT-'))
    n_mito = mito_mask.sum()
    if n_mito > 0:
        adata = adata[:, ~mito_mask].copy()
        print(f"[Preproc] Removed {n_mito} mitochondrial genes")
    return adata


def prepare_for_model(adata: ad.AnnData,
                      gene_list: Optional[List[str]] = None) -> np.ndarray:
    """Extract scaled expression matrix for model input."""
    if gene_list is not None:
        available = [g for g in gene_list if g in adata.var_names]
        if len(available) < len(gene_list):
            missing = len(gene_list) - len(available)
            print(f"  [Prep] WARNING: {missing} genes not found")
        adata_sub = adata[:, available]
    elif 'highly_variable' in adata.var.columns:
        adata_sub = adata[:, adata.var['highly_variable']]
    else:
        adata_sub = adata

    X = adata_sub.X
    if sparse.issparse(X):
        X = X.toarray()
    X = np.array(X, dtype=np.float32)

    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    X = (X - means) / stds
    return X


def standard_pipeline(adata: ad.AnnData, config: dict) -> ad.AnnData:
    """Run full preprocessing: QC -> Normalize -> HVG -> PCA -> UMAP."""
    print("\n[Preproc] Running standard preprocessing pipeline...")

    qc_config = config.get('qc', {})
    adata = run_qc(
        adata,
        min_genes=qc_config.get('min_genes', 200),
        max_genes=qc_config.get('max_genes', 6000),
        min_cells=qc_config.get('min_cells', 3),
        max_pct_mito=qc_config.get('max_pct_mito', 15)
    )
    adata = normalize_and_log(adata)
    adata = select_hvg(adata, n_top_genes=config.get('n_hvg', 4000),
                       flavor=config.get('hvg_flavor', 'seurat_v3'))

    print("[Preproc] Computing PCA and UMAP...")
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver='arpack', n_comps=50)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40)
    sc.tl.umap(adata)

    print(f"[Preproc] Pipeline complete: "
          f"{adata.n_obs} cells x {adata.n_vars} genes")
    return adata
