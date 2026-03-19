"""
Plotting Utilities
==================
Publication-quality figure styling matching Manuscript 1.
Vivid colors, large fonts, ggplot-like styling.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Optional, List
from scipy import stats


# ── Cell type family mapping (Tabula Muris naming) ──────────────────────────
FAMILY_MAP = {
    "CD4-positive, alpha-beta T cell": "T cells",
    "CD8-positive, alpha-beta T cell": "T cells",
    "T cell": "T cells",
    "regulatory T cell": "T cells",
    "mature NK T cell": "NK / NKT",
    "NK cell": "NK / NKT",
    "B cell": "B cells",
    "plasma cell": "B cells",
    "classical monocyte": "Monocyte",
    "non-classical monocyte": "Monocyte",
    "intermediate monocyte": "Monocyte",
    "alveolar macrophage": "Macrophage",
    "lung macrophage": "Macrophage",
    "myeloid dendritic cell": "Dendritic",
    "plasmacytoid dendritic cell": "Dendritic",
    "dendritic cell": "Dendritic",
    "neutrophil": "Granulocyte",
    "basophil": "Granulocyte",
    "fibroblast of lung": "Fibro & Peri",
    "pulmonary interstitial fibroblast": "Fibro & Peri",
    "adventitial cell": "Fibro & Peri",
    "pericyte cell": "Fibro & Peri",
    "bronchial smooth muscle cell": "Smooth Muscle",
    "smooth muscle cell of the pulmonary artery": "Smooth Muscle",
    "endothelial cell of lymphatic vessel": "Endothelial",
    "vein endothelial cell": "Endothelial",
    "type II pneumocyte": "Epithelial",
    "ciliated columnar cell of tracheobronchial tree": "Epithelial",
    "club cell of bronchiole": "Epithelial",
    "lung neuroendocrine cell": "Epithelial",
}
# Make idempotent: already-coarsened labels map to themselves
for _fam in set(FAMILY_MAP.values()):
    FAMILY_MAP.setdefault(_fam, _fam)

FAMILY_COLORS = {
    "T cells": "#d62728", "NK / NKT": "#ff7f0e", "B cells": "#1f77b4",
    "Monocyte": "#2ca02c", "Macrophage": "#98df8a", "Dendritic": "#9467bd",
    "Granulocyte": "#bcbd22", "Fibro & Peri": "#8c564b",
    "Smooth Muscle": "#e377c2", "Endothelial": "#17becf",
    "Epithelial": "#7f7f7f",
}

AGE_COLORS = {"young": "#4daf4a", "mid": "#ff7f00", "old": "#e41a1c"}

DATASET_COLORS = {"tabula": "#1f77b4", "calico": "#ff7f0e",
                   "lung_atlas": "#2ca02c", "wu_2023": "#d62728"}


def setup_style(config: Optional[dict] = None):
    """Set matplotlib defaults for publication-quality figures."""
    cfg = config or {}
    font_axis = cfg.get('font_size_axis', 18)
    font_title = cfg.get('font_size_title', 20)
    font_tick = cfg.get('font_size_tick', 16)
    border = cfg.get('border_color', '#CCCCCC')

    plt.rcParams.update({
        'font.size': font_tick,
        'axes.titlesize': font_title,
        'axes.labelsize': font_axis,
        'xtick.labelsize': font_tick,
        'ytick.labelsize': font_tick,
        'legend.fontsize': font_tick - 2,
        'axes.edgecolor': border,
        'axes.linewidth': 0.8,
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
        'savefig.dpi': cfg.get('dpi', 300),
    })
    sns.set_palette("Dark2")


def get_vivid_palette(n_colors: int) -> list:
    if n_colors <= 8:
        return sns.color_palette("Dark2", n_colors)
    return sns.color_palette("tab10", n_colors)

get_pastel_palette = get_vivid_palette


def add_panel_label(ax, label: str, x: float = -0.1, y: float = 1.1,
                    fontsize: int = 22, fontweight: str = "bold"):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=fontweight, va='top', ha='right')


def save_figure(fig, path: str, dpi: int = 300):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.',
                exist_ok=True)
    png_path = path if path.endswith('.png') else path.rsplit('.', 1)[0] + '.png'
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    pdf_path = path.rsplit('.', 1)[0] + '.pdf'
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"[Figure] Saved: {png_path} and {pdf_path}")
    plt.close(fig)


def plot_umap(coords, labels, ax=None, title=None, palette=None,
              point_size=8, alpha=0.6):
    """Plot UMAP from coordinates array and labels."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    uniq = sorted(set(labels))
    if palette is None:
        colors_list = get_vivid_palette(len(uniq))
        palette = {lab: colors_list[i] for i, lab in enumerate(uniq)}

    colors = [palette.get(l, '#999999') for l in labels]
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=point_size,
               alpha=alpha, rasterized=True, linewidths=0, edgecolors='none')

    if title:
        ax.set_title(title, fontsize=20)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=palette.get(l, '#999999'), markersize=8,
               label=l) for l in uniq]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.05),
              fontsize=10, frameon=False, ncol=max(1, len(uniq) // 2))
    return ax


def plot_scatter_with_regression(x, y, ax=None, xlabel="", ylabel="",
                                  title="", color=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    x, y = np.asarray(x), np.asarray(y)
    colors = color or sns.color_palette("Dark2")[0]
    ax.scatter(x, y, alpha=0.4, s=15, c=[colors], edgecolors='none')

    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() > 2:
        slope, intercept, r, p, se = stats.linregress(x[mask], y[mask])
        x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'k--', alpha=0.7,
                linewidth=1.5)
        r2 = r ** 2
        ax.text(0.05, 0.95, f'R² = {r2:.3f}\nr = {r:.3f}',
                transform=ax.transAxes, fontsize=14, va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, ':', color='#CCCCCC', alpha=0.8, linewidth=1)
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_title(title, fontsize=20)
    return ax


def plot_bar_chart(values, labels, ax=None, ylabel="", title="",
                   horizontal=False, colors=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    n = len(values)
    if colors is None:
        colors = ['black'] * n

    if horizontal:
        bars = ax.barh(range(n), values, color=colors, edgecolor='white')
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels)
        ax.set_xlabel(ylabel, fontsize=18)
    else:
        bars = ax.bar(range(n), values, color=colors, edgecolor='white')
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel(ylabel, fontsize=18)

    ax.set_title(title, fontsize=20)
    return ax


def plot_heatmap(data, row_labels, col_labels, ax=None, title="",
                 cmap="RdBu_r", **kwargs):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    df = pd.DataFrame(data, index=row_labels, columns=col_labels)
    sns.heatmap(df, ax=ax, cmap=cmap, linewidths=0.5, linecolor='white',
                annot=True, fmt='.2f', cbar_kws={'shrink': 0.8}, **kwargs)
    ax.set_title(title, fontsize=20)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    return ax


def plot_training_curves(history: dict, save_path: Optional[str] = None):
    setup_style()
    fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    epochs = range(1, len(history['train_loss']) + 1)
    colors = get_vivid_palette(4)

    ax1.plot(epochs, history['train_loss'], '-', color=colors[0], linewidth=2,
             label='Train Loss', alpha=0.9)
    ax1.plot(epochs, history['val_loss'], '-', color=colors[1], linewidth=2,
             label='Val Loss', alpha=0.9)
    ax1.set_xlabel('Epoch', fontsize=18)
    ax1.set_ylabel('Loss (MSE)', fontsize=18, color=colors[0])
    ax1.tick_params(axis='y', labelcolor=colors[0])

    if 'val_r2' in history:
        ax2 = ax1.twinx()
        ax2.plot(epochs, history['val_r2'], '--', color=colors[2], linewidth=2,
                 label='Val R²', alpha=0.9)
        ax2.set_ylabel('R²', fontsize=18, color=colors[2])
        ax2.tick_params(axis='y', labelcolor=colors[2])
        ax2.set_ylim(-0.1, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    if 'val_r2' in history:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2,
                   bbox_to_anchor=(1.15, 1.0), loc='upper left',
                   fontsize=14, framealpha=0.9)
    else:
        ax1.legend(bbox_to_anchor=(1.15, 1.0), loc='upper left',
                   fontsize=14, framealpha=0.9)

    ax1.set_title('Training Progress', fontsize=20)
    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)
    return fig
