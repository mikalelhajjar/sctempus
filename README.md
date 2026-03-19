# scTempus

**Hierarchical multi-task deep learning for single-cell transcriptomics.**

scTempus trains a shared encoder with per-cell-type prediction heads to model continuous variables (age, disease severity, pseudotime, etc.) from scRNA-seq data. Its hierarchical architecture naturally separates universal driver genes — shared across all cell types via the encoder — from cell-type-specific drivers captured by individual heads. The pipeline automatically classifies these gene programs, runs ablation analysis, computes aging velocity, and analyzes cell-cell communication.

## Installation

```bash
git clone <repo-url> && cd scTempus
pip install -e .

# Optional: GO enrichment and cell communication
pip install -e ".[all]"
```

**Requirements:** Python >= 3.9, PyTorch >= 1.12, scanpy >= 1.9

## Quick Start

```bash
sctempus run --config config.yaml
```

Or run specific phases:

```bash
sctempus run --config config.yaml --phases 1,2,3
```

## Config Template

```yaml
data:
  h5ad_path: path/to/data.h5ad      # local path to h5ad file
  # download_url: https://...        # optional: download if h5ad_path doesn't exist
  cell_type_column: cell_type        # column in .obs with cell type labels
  target_column: age_months          # target variable in .obs
  target_unit: months                # unit label for axis titles

qc:
  min_genes: 200
  max_genes: 6000
  min_cells: 3
  max_pct_mito: 15

n_hvg: 4000

model:
  input_dim: 4000                    # should match n_hvg
  hidden_dims: [512, 256, 128]       # shared encoder layers
  head_dims: [64, 32]                # per-cell-type head layers
  dropout_encoder: 0.2
  dropout_head: 0.15

training:
  stage1_epochs: 400                 # high ceiling -- early stopping handles actual stopping
  stage2_epochs: 100                 # fine-tuning ceiling
  batch_size: 256
  lr_stage1: 0.0005
  lr_stage2: 0.00005
  patience_stage1: 25
  patience_stage2: 15
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15

max_cells_per_type: 5000             # per-cell-type cap to avoid data bottleneck
organism: mmusculus                   # for GO enrichment (hsapiens, mmusculus, etc.)
seed: 42

# Optional: cell type groups for communication analysis
# cell_type_groups:
#   immune: [T cells, B cells, Macrophage]
#   structural: [Fibroblast, Endothelial]
```

## Best-Suited Datasets

scTempus works best with:

- **Continuous target variable** (age, disease score, pseudotime, drug dose)
- **Multiple cell types** (3+ for meaningful multi-task learning)
- **Sufficient cells per cell type per target value** (~50+ ideal)
- **Multiple target values** (5+ unique timepoints/scores)
- **Raw counts or pre-QC'd data** (pipeline handles QC)

Examples: Tabula Muris Senis, Mouse Cell Atlas, CellxGene aging datasets, disease progression cohorts.

## Pipeline Phases

| Phase | Description |
|-------|-------------|
| 1 | **Data acquisition** — download or validate h5ad file |
| 2 | **Preprocessing** — QC, downsample, HVG selection, normalize, PCA/UMAP |
| 3 | **Training** — 2-stage hierarchical model + baseline comparisons |
| 4 | **Gene programs** — gradient-based importance, 3-tier classification |
| 5 | **Ablation** — progressive driver gene removal, per-cell-type impact |
| 6 | **Visualization** — 5-figure suite (model overview, gene programs, heatmap, communication, velocity) |
| 7 | **Aging velocity** — early/late velocity per cell type, gene kinetics |
| 8 | **Cell communication** — L-R scoring, communication velocity, top axes |

## Model Architecture

**Stage 1:** Shared encoder (configurable MLP) + per-cell-type prediction heads trained jointly with MSE loss, Adam optimizer, and early stopping.

**Stage 2:** Encoder frozen; each cell-type head fine-tuned independently on its own cells.

The model automatically adapts to dataset characteristics:
- **Full mode:** all cell types have sufficient coverage
- **Focused mode:** only well-covered cell types included
- **Flat mode:** single shared head when too few cell types

## Output Structure

```
sctempus_results/
├── data/
│   ├── model_ready.h5ad
│   ├── gene_list.csv
│   └── umap_coords.csv
├── checkpoints/
│   ├── best_model_stage1.pth
│   ├── best_model_final.pth
│   └── training_history.json
├── results/
│   ├── model_performance/
│   │   ├── test_set_performance.csv
│   │   ├── per_celltype_performance.csv
│   │   ├── test_predictions.csv
│   │   └── baseline_comparison.csv
│   ├── gene_programs/
│   │   ├── gene_classification.csv
│   │   ├── gene_importance_per_celltype.csv
│   │   └── universal_genes_ranked.csv
│   ├── ablation/
│   │   ├── ablation_curve.csv
│   │   └── ablation_per_celltype.csv
│   ├── velocity/
│   │   ├── velocity_results.csv
│   │   ├── driver_gene_kinetics.csv
│   │   └── gene_dynamics.csv
│   └── cell_communication/
│       ├── communication_matrix.csv
│       ├── communication_velocity.csv
│       └── top_communication_axes.csv
└── figures/
    ├── figure1_model_overview.{png,pdf}
    ├── figure2_gene_programs.{png,pdf}
    ├── figure3_gene_heatmap.{png,pdf}
    ├── figure4_communication.{png,pdf}
    └── figure5_velocity.{png,pdf}
```

## Visualizations

- **Figure 1 (Model Overview):** UMAP, predicted vs true, per-cell-type R², cell counts, training curves, ablation
- **Figure 2 (Gene Programs):** Top universal drivers, cell-type driver ownership, GO enrichment (universal + per-cell-type)
- **Figure 3 (Gene Heatmap):** Z-scored gene importance across cell types (top 50 drivers, clustered)
- **Figure 4 (Communication):** Communication heatmap, velocity heatmap, top axes, driver L-R roles
- **Figure 5 (Velocity):** Early/late velocity heatmap, rate ratio barplot, gene tornado plot, gene × cell type velocity

## Programmatic API

```python
from sctempus import run_pipeline, RunContext

ctx = RunContext("config.yaml", output_dir="./my_results")
run_pipeline(ctx)

# Run specific phases
run_pipeline(ctx, phases=[1, 2, 3])
```

## Citation

If you use scTempus in your research, please cite:

> [Citation pending]
