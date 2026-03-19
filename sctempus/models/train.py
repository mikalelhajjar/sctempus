"""
Two-Stage Training Pipeline
============================
Stage 1: Pre-train encoder + all heads jointly
Stage 2: Fine-tune individual heads with frozen encoder
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')

from sctempus.utils import evaluation


# -- Dataset ------------------------------------------------------------------

class AgingDataset(Dataset):
    """PyTorch Dataset for single-cell aging data."""

    def __init__(self, expression_matrix, ages, cell_types, gene_names=None, datasets=None):
        self.X = torch.FloatTensor(expression_matrix)
        self.y = torch.FloatTensor(np.asarray(ages, dtype=np.float32))
        self.cell_types = list(cell_types)
        self.gene_names = gene_names
        self.datasets = list(datasets) if datasets is not None else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.cell_types[idx]


def collate_fn(batch):
    """Custom collate for mixed cell type batches."""
    X = torch.stack([b[0] for b in batch])
    y = torch.stack([b[1] for b in batch])
    cell_types = [b[2] for b in batch]
    return X, y, cell_types


# -- Stage 1 ------------------------------------------------------------------

def train_stage1(model, train_loader, val_loader, config, device, save_dir):
    """
    Stage 1: Joint pre-training of encoder + all heads.
    MSE loss, Adam optimizer, early stopping.
    """
    print("\n" + "=" * 60)
    print("STAGE 1: Joint Pre-training")
    print("=" * 60)

    epochs = config.get('stage1_epochs', 100)
    lr = config.get('lr_stage1', 0.001)
    patience = config.get('patience_stage1', 10)

    weight_decay = config.get('weight_decay', 1e-5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler_patience = config.get('scheduler_patience', 5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=scheduler_patience, factor=0.5)
    criterion = nn.MSELoss()

    history = {'train_loss': [], 'val_loss': [], 'val_r2': [], 'lr': []}
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False)
        for X_batch, y_batch, ct_batch in pbar:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch, ct_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('grad_clip', 1.0))
            optimizer.step()
            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Validation
        model.eval()
        val_preds_all, val_true_all = [], []
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch, ct_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch, ct_batch)
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())
                val_preds_all.extend(preds.cpu().numpy())
                val_true_all.extend(y_batch.cpu().numpy())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        metrics = evaluation.compute_regression_metrics(
            np.array(val_true_all), np.array(val_preds_all))
        val_r2 = metrics['r2']

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        history['val_r2'].append(float(val_r2))
        history['lr'].append(float(current_lr))

        print(f"  Epoch {epoch+1}/{epochs} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | R2: {val_r2:.4f} | LR: {current_lr:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_r2': val_r2,
                'config': model.config,
            }, os.path.join(save_dir, 'best_model_stage1.pth'))
            print(f"    * Best model saved (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  Early stopping at epoch {epoch+1}")
                break

    ckpt = torch.load(os.path.join(save_dir, 'best_model_stage1.pth'), weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"\n  Stage 1 done. Best val loss: {ckpt['val_loss']:.4f}, R2: {ckpt['val_r2']:.4f}")
    return model, history


# -- Stage 2 ------------------------------------------------------------------

def train_stage2(model, train_dataset, val_dataset, config, device, save_dir):
    """
    Stage 2: Fine-tune each cell-type head with frozen encoder.
    """
    print("\n" + "=" * 60)
    print("STAGE 2: Cell-Type-Specific Fine-Tuning")
    print("=" * 60)

    model.freeze_encoder()
    epochs = config.get('stage2_epochs', 50)
    lr = config.get('lr_stage2', 0.0001)
    patience = config.get('patience_stage2', 5)
    batch_size = config.get('batch_size', 256)

    history_stage2 = {}

    for ct in tqdm(model.cell_types, desc="Fine-tuning heads"):
        train_mask = [i for i, c in enumerate(train_dataset.cell_types) if c == ct]
        val_mask = [i for i, c in enumerate(val_dataset.cell_types) if c == ct]

        if len(train_mask) < 10:
            print(f"  Skipping {ct}: only {len(train_mask)} cells")
            continue

        print(f"\n  Fine-tuning: {ct} ({len(train_mask)} train, {len(val_mask)} val)")

        ct_train = AgingDataset(
            train_dataset.X[train_mask].numpy(),
            train_dataset.y[train_mask].numpy(),
            [train_dataset.cell_types[i] for i in train_mask]
        )
        ct_val = AgingDataset(
            val_dataset.X[val_mask].numpy(),
            val_dataset.y[val_mask].numpy(),
            [val_dataset.cell_types[i] for i in val_mask]
        ) if len(val_mask) > 0 else None

        ct_train_loader = DataLoader(ct_train, batch_size=batch_size, shuffle=True,
                                     collate_fn=collate_fn, drop_last=(len(ct_train) > batch_size))
        ct_val_loader = DataLoader(ct_val, batch_size=batch_size,
                                   collate_fn=collate_fn) if ct_val else None

        ct_key = model._sanitize_name(ct)
        head_optimizer = torch.optim.Adam(model.heads[ct_key].parameters(), lr=lr)
        criterion = nn.MSELoss()

        best_loss = float('inf')
        ct_patience = 0
        ct_history = {'train_loss': [], 'val_loss': []}

        for epoch in range(epochs):
            model.heads[ct_key].train()
            model.encoder.eval()

            losses = []
            for X_b, y_b, ct_b in ct_train_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                head_optimizer.zero_grad()
                preds = model.forward_single_type(X_b, ct)
                loss = criterion(preds, y_b)
                loss.backward()
                head_optimizer.step()
                losses.append(loss.item())

            ct_history['train_loss'].append(float(np.mean(losses)))

            if ct_val_loader:
                model.heads[ct_key].eval()
                val_losses = []
                with torch.no_grad():
                    for X_b, y_b, ct_b in ct_val_loader:
                        X_b, y_b = X_b.to(device), y_b.to(device)
                        preds = model.forward_single_type(X_b, ct)
                        val_losses.append(criterion(preds, y_b).item())
                val_loss = np.mean(val_losses)
                ct_history['val_loss'].append(float(val_loss))

                if val_loss < best_loss:
                    best_loss = val_loss
                    ct_patience = 0
                else:
                    ct_patience += 1
                    if ct_patience >= patience:
                        break

        history_stage2[ct] = ct_history
        print(f"    Final train loss: {ct_history['train_loss'][-1]:.4f}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': model.config,
        'stage2_history': {k: v for k, v in history_stage2.items()},
    }, os.path.join(save_dir, 'best_model_final.pth'))

    model.unfreeze_encoder()
    print("\n  Stage 2 complete. Final model saved.")
    return model, history_stage2


# -- Test Evaluation ----------------------------------------------------------

def evaluate_test_set(model, test_dataset, config, device, save_dir):
    """Evaluate on held-out test set."""
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)

    model.eval()
    test_loader = DataLoader(test_dataset, batch_size=config.get('batch_size', 256),
                             collate_fn=collate_fn)

    all_preds, all_true, all_ct = [], [], []
    with torch.no_grad():
        for X_b, y_b, ct_b in tqdm(test_loader, desc="Evaluating"):
            X_b = X_b.to(device)
            preds = model(X_b, ct_b)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(y_b.numpy())
            all_ct.extend(ct_b)

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    overall = evaluation.compute_regression_metrics(all_true, all_preds)
    print(f"\n  Overall Metrics:")
    for k, v in overall.items():
        print(f"    {k}: {v:.4f}")

    per_ct = evaluation.compute_per_celltype_metrics(all_true, all_preds, all_ct)
    print(f"\n  Per-Cell-Type:")
    for _, row in per_ct.iterrows():
        print(f"    {row['cell_type']}: R2={row['r2']:.4f}, MAE={row['mae']:.2f}")

    # Save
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


# -- Cell Type Technical QC ---------------------------------------------------

def run_celltype_technical_qc(per_ct, adata, save_dir, config=None):
    """
    Check per-cell-type performance for technical issues.
    """
    qc_cfg = (config or {}).get('celltype_qc', {})
    min_cells = qc_cfg.get('min_cells', 30)
    min_age_groups = qc_cfg.get('min_age_groups', 3)
    min_cells_per_age = qc_cfg.get('min_cells_per_age', 10)
    max_mae_zscore = qc_cfg.get('max_mae_zscore', 2.0)
    min_r2 = qc_cfg.get('min_r2', -0.5)

    print("\n" + "=" * 60)
    print("CELL TYPE TECHNICAL QC")
    print("=" * 60)

    qc_df = evaluation.check_celltype_technical_quality(
        per_ct, adata,
        min_cells=min_cells,
        min_age_groups=min_age_groups,
        min_cells_per_age=min_cells_per_age,
        max_mae_zscore=max_mae_zscore,
        min_r2=min_r2,
    )

    passed = qc_df[~qc_df['technically_failed']]
    failed = qc_df[qc_df['technically_failed']]

    print(f"\n  Cell types checked: {len(qc_df)}")
    print(f"  Passed QC: {len(passed)}")
    print(f"  Failed QC: {len(failed)}")

    if len(failed) > 0:
        print("\n  Flagged cell types (technical issues):")
        for _, row in failed.iterrows():
            print(f"    {row['cell_type']}: {row['reason']}")
    else:
        print("\n  All cell types passed technical QC.")

    # Save report
    perf_dir = os.path.join(save_dir, 'model_performance')
    os.makedirs(perf_dir, exist_ok=True)
    qc_path = os.path.join(perf_dir, 'celltype_technical_qc.csv')
    qc_df.to_csv(qc_path, index=False)
    print(f"\n  QC report saved: {qc_path}")

    failed_cts = failed['cell_type'].tolist()
    return qc_df, failed_cts


# -- Main Entry Point ---------------------------------------------------------

def run_training(config_path=None, data_path=None, save_dir=None, results_dir=None):
    """Run complete training pipeline.

    Args:
        config_path: Path to config YAML.
        data_path: Path to model_ready.h5ad.
        save_dir: Checkpoint save directory.
        results_dir: Results output directory.
    """
    from sctempus.utils import data_utils, preprocessing, plotting
    from sctempus.models import hierarchical_model

    config = data_utils.load_config(config_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Using device: {device}")

    save_dir = save_dir or 'checkpoints'
    results_dir = results_dir or 'results'
    fig_dir = os.path.join(results_dir, 'figures')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Load data
    if not os.path.exists(data_path):
        print("ERROR: model_ready.h5ad not found. Run preprocessing steps first.")
        return None, None, None, None, []

    adata = data_utils.load_dataset(data_path, "model-ready data")

    # Filter to cells marked for analysis (sparse timepoints excluded)
    if 'include_in_analysis' in adata.obs.columns:
        n_before = adata.n_obs
        adata = adata[adata.obs['include_in_analysis']].copy()
        print(f"  Filtered by include_in_analysis: {n_before} -> {adata.n_obs} cells")

    gene_list = list(adata.var_names)
    if 'highly_variable' in adata.var.columns:
        hvg_genes = list(adata.var_names[adata.var['highly_variable']])
        if len(hvg_genes) > 0:
            gene_list = hvg_genes

    target_col = config.get('data', {}).get('target_column', 'age_months')
    ct_col = config.get('data', {}).get('cell_type_column', 'cell_type')

    X = preprocessing.prepare_for_model(adata, gene_list)
    ages = adata.obs[target_col].values.astype(np.float32)
    cell_types_list = adata.obs[ct_col].values.tolist()
    unique_ct = sorted(set(cell_types_list))

    print(f"  Genes: {len(gene_list)}, Cells: {X.shape[0]}, Cell types: {len(unique_ct)}")
    print(f"  Cell types: {unique_ct}")

    # Splits
    train_adata, val_adata, test_adata = data_utils.create_stratified_splits(
        adata, config['training']['train_split'], config['training']['val_split'],
        config['training']['test_split'], config.get('seed', 42)
    )

    train_datasets = train_adata.obs['dataset'].tolist() if 'dataset' in train_adata.obs.columns else None
    val_datasets = val_adata.obs['dataset'].tolist() if 'dataset' in val_adata.obs.columns else None
    test_datasets = test_adata.obs['dataset'].tolist() if 'dataset' in test_adata.obs.columns else None

    train_ds = AgingDataset(preprocessing.prepare_for_model(train_adata, gene_list),
                            train_adata.obs[target_col].values, train_adata.obs[ct_col].tolist(),
                            gene_list, datasets=train_datasets)
    val_ds = AgingDataset(preprocessing.prepare_for_model(val_adata, gene_list),
                          val_adata.obs[target_col].values, val_adata.obs[ct_col].tolist(),
                          gene_list, datasets=val_datasets)
    test_ds = AgingDataset(preprocessing.prepare_for_model(test_adata, gene_list),
                           test_adata.obs[target_col].values, test_adata.obs[ct_col].tolist(),
                           gene_list, datasets=test_datasets)

    bs = config['training']['batch_size']
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, collate_fn=collate_fn, num_workers=0)

    # Build model
    model = hierarchical_model.HierarchicalAgingModel(
        input_dim=len(gene_list),
        encoder_hidden_dims=config['model']['hidden_dims'],
        head_hidden_dims=config['model']['head_dims'],
        encoder_dropout=config['model']['dropout_encoder'],
        head_dropout=config['model']['dropout_head'],
        cell_types=unique_ct
    ).to(device)
    model.summary()

    # Train
    model, history1 = train_stage1(model, train_loader, val_loader, config['training'], device, save_dir)
    model, history2 = train_stage2(model, train_ds, val_ds, config['training'], device, save_dir)

    # Save history
    full_history = {'stage1': history1, 'stage2': {k: v for k, v in history2.items()}}
    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(full_history, f, indent=2, default=str)

    # Plot training curves
    plotting.setup_style(config.get('figures', {}))
    plotting.plot_training_curves(history1, save_path=os.path.join(fig_dir, 'training_curves.png'))

    # Test evaluation
    overall, per_ct, pred_df = evaluate_test_set(model, test_ds, config['training'], device, results_dir)

    # Cell type technical QC checkpoint
    qc_df, failed_cts = run_celltype_technical_qc(per_ct, adata, results_dir, config=config)
    if failed_cts:
        print(f"\n  WARNING: {len(failed_cts)} cell type(s) flagged for technical issues: {failed_cts}")
        print("  These will be excluded from downstream analyses.")

        pred_df_clean = pred_df[~pred_df['cell_type'].isin(failed_cts)]
        if len(pred_df_clean) > 0:
            overall_clean = evaluation.compute_regression_metrics(
                pred_df_clean['true_age'].values, pred_df_clean['predicted_age'].values)
            per_ct_clean = per_ct[~per_ct['cell_type'].isin(failed_cts)]

            print(f"\n  Cleaned Metrics (excluding {len(failed_cts)} failed cell types):")
            for k, v in overall_clean.items():
                print(f"    {k}: {v:.4f}")

            perf_dir = os.path.join(results_dir, 'model_performance')
            os.makedirs(perf_dir, exist_ok=True)
            pd.DataFrame([overall_clean]).to_csv(
                os.path.join(perf_dir, 'test_set_performance.csv'), index=False)
            per_ct_clean.to_csv(
                os.path.join(perf_dir, 'per_celltype_performance.csv'), index=False)
            pred_df_clean.to_csv(
                os.path.join(perf_dir, 'test_predictions.csv'), index=False)

            overall = overall_clean

    # Save gene list for downstream use
    gene_list_dir = os.path.dirname(data_path)
    pd.DataFrame({'gene': gene_list}).to_csv(
        os.path.join(gene_list_dir, 'gene_list.csv'), index=False)

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    return model, full_history, overall, per_ct, failed_cts


if __name__ == '__main__':
    run_training()
