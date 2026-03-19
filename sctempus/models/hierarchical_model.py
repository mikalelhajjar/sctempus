"""
Hierarchical Multi-Task Aging Model
====================================
2-level architecture:
  Level 1: SharedEncoder learns universal aging features across all cell types
  Level 2: CellTypeHead(s) specialize predictions for each cell type

Architecture:
  Input (n_genes) -> SharedEncoder (512->256->256) -> CellTypeHead (128->64->1) -> age
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from typing import List, Optional, Dict


class SharedEncoder(nn.Module):
    """
    Universal aging feature extractor shared across all cell types.

    Architecture: input_dim -> 512 -> 256 -> 256
    Each layer: Linear -> BatchNorm -> ReLU -> Dropout
    """

    def __init__(self, input_dim: int = 1985, hidden_dims: Optional[List[int]] = None,
                 dropout: float = 0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 256]

        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append((f'linear_{i}', nn.Linear(prev_dim, h_dim)))
            layers.append((f'bn_{i}', nn.BatchNorm1d(h_dim)))
            layers.append((f'relu_{i}', nn.ReLU()))
            layers.append((f'dropout_{i}', nn.Dropout(dropout)))
            prev_dim = h_dim

        self.encoder = nn.Sequential(OrderedDict(layers))
        self.output_dim = hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """gene expression -> universal aging features (256-dim)"""
        return self.encoder(x)


class CellTypeHead(nn.Module):
    """
    Cell-type-specific prediction head.

    Architecture: 256 -> 128 -> 64 -> 1 (regression output)
    """

    def __init__(self, input_dim: int = 256, hidden_dims: Optional[List[int]] = None,
                 dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append((f'linear_{i}', nn.Linear(prev_dim, h_dim)))
            layers.append((f'ln_{i}', nn.LayerNorm(h_dim)))
            layers.append((f'relu_{i}', nn.ReLU()))
            layers.append((f'dropout_{i}', nn.Dropout(dropout)))
            prev_dim = h_dim

        layers.append(('output', nn.Linear(prev_dim, 1)))
        self.head = nn.Sequential(OrderedDict(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """universal features -> predicted age (scalar)"""
        return self.head(x).squeeze(-1)


class HierarchicalAgingModel(nn.Module):
    """
    Complete hierarchical multi-task aging model.
    One SharedEncoder + multiple CellTypeHeads (one per cell type).

    Args:
        input_dim: Number of input genes.
        encoder_hidden_dims: Encoder layer sizes.
        head_hidden_dims: Head layer sizes.
        encoder_dropout: Dropout for encoder.
        head_dropout: Dropout for heads.
        cell_types: List of cell type names.
    """

    def __init__(self, input_dim: int = 1985, encoder_hidden_dims: Optional[List[int]] = None,
                 head_hidden_dims: Optional[List[int]] = None, encoder_dropout: float = 0.3,
                 head_dropout: float = 0.2, cell_types: Optional[List[str]] = None):
        super().__init__()

        if encoder_hidden_dims is None:
            encoder_hidden_dims = [512, 256, 256]
        if head_hidden_dims is None:
            head_hidden_dims = [128, 64]
        if cell_types is None:
            cell_types = ['Unknown']

        self.cell_types = list(cell_types)
        self.cell_type_to_idx = {ct: i for i, ct in enumerate(self.cell_types)}

        self.encoder = SharedEncoder(input_dim, encoder_hidden_dims, encoder_dropout)

        self.heads = nn.ModuleDict({
            self._sanitize_name(ct): CellTypeHead(
                self.encoder.output_dim, head_hidden_dims, head_dropout
            )
            for ct in self.cell_types
        })

        self.config = {
            'input_dim': input_dim,
            'encoder_hidden_dims': encoder_hidden_dims,
            'head_hidden_dims': head_hidden_dims,
            'encoder_dropout': encoder_dropout,
            'head_dropout': head_dropout,
            'cell_types': self.cell_types,
        }

    @staticmethod
    def _sanitize_name(cell_type: str) -> str:
        """Convert cell type name to valid module dict key."""
        return cell_type.replace(' ', '_').replace('/', '_').replace('-', '_')

    def forward(self, x: torch.Tensor, cell_type_labels: list) -> torch.Tensor:
        """
        Forward pass handling mixed batches of different cell types.

        Args:
            x: Gene expression (batch_size, n_genes).
            cell_type_labels: List of cell type names (batch_size,).

        Returns:
            Age predictions (batch_size,).
        """
        features = self.encoder(x)
        predictions = torch.zeros(x.shape[0], device=x.device)

        for ct in self.cell_types:
            ct_key = self._sanitize_name(ct)
            mask = torch.tensor([label == ct for label in cell_type_labels],
                                device=x.device, dtype=torch.bool)
            if mask.any():
                predictions[mask] = self.heads[ct_key](features[mask])

        return predictions

    def forward_single_type(self, x: torch.Tensor, cell_type: str) -> torch.Tensor:
        """Forward pass for a single cell type (no routing overhead)."""
        features = self.encoder(x)
        return self.heads[self._sanitize_name(cell_type)](features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract universal aging features (encoder output)."""
        return self.encoder(x)

    def freeze_encoder(self):
        """Freeze shared encoder for Stage 2 fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("[Model] Encoder frozen.")

    def unfreeze_encoder(self):
        """Unfreeze shared encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        print("[Model] Encoder unfrozen.")

    def get_head(self, cell_type: str) -> CellTypeHead:
        """Get head module for a specific cell type."""
        return self.heads[self._sanitize_name(cell_type)]

    def add_cell_type(self, cell_type: str, head_hidden_dims=None, head_dropout=0.2):
        """Add a new cell type head (for transfer learning)."""
        if head_hidden_dims is None:
            head_hidden_dims = self.config['head_hidden_dims']
        ct_key = self._sanitize_name(cell_type)
        self.heads[ct_key] = CellTypeHead(self.encoder.output_dim, head_hidden_dims, head_dropout)
        self.cell_types.append(cell_type)
        self.cell_type_to_idx[cell_type] = len(self.cell_types) - 1
        print(f"[Model] Added head for '{cell_type}'.")

    def count_parameters(self) -> Dict:
        """Count trainable parameters per component."""
        enc = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        heads = {}
        for ct in self.cell_types:
            ct_key = self._sanitize_name(ct)
            heads[ct] = sum(p.numel() for p in self.heads[ct_key].parameters() if p.requires_grad)
        return {'total': enc + sum(heads.values()), 'encoder': enc, 'heads': heads}

    def summary(self):
        """Print model summary."""
        p = self.count_parameters()
        print("=" * 60)
        print("HierarchicalAgingModel Summary")
        print("=" * 60)
        print(f"  Input dim:      {self.config['input_dim']}")
        print(f"  Encoder dims:   {self.config['encoder_hidden_dims']}")
        print(f"  Head dims:      {self.config['head_hidden_dims']}")
        print(f"  Cell types:     {len(self.cell_types)}")
        print(f"  Encoder params: {p['encoder']:,}")
        for ct, n in p['heads'].items():
            print(f"  Head [{ct}]: {n:,}")
        print(f"  Total params:   {p['total']:,}")
        print("=" * 60)
