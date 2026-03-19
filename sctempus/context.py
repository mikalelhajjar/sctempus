"""
RunContext — Configuration and path management for scTempus pipeline runs.
"""

import os
import yaml


class RunContext:
    """Holds configuration, paths, and metadata for a pipeline run.

    Parameters
    ----------
    config_path : str
        Path to a YAML config file.
    output_dir : str, optional
        Override the output directory (default: ``./sctempus_results``).
    """

    def __init__(self, config_path, output_dir=None):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.config_path = os.path.abspath(config_path)

        # Core metadata from config
        data_cfg = self.config.get('data', {})
        self.h5ad_path = data_cfg.get('h5ad_path', '')
        self.download_url = data_cfg.get('download_url', '')
        self.cell_type_column = data_cfg.get('cell_type_column', 'cell_type')
        self.target_column = data_cfg.get('target_column', 'age_months')
        self.target_unit = data_cfg.get('target_unit', 'months')

        # Organism for GO enrichment / OmniPath
        self.organism = self.config.get('organism', 'mmusculus')

        # Cell type groups (optional, for grouped communication analysis)
        self.cell_type_groups = self.config.get('cell_type_groups', None)

        # Output directories
        self.output_dir = os.path.abspath(output_dir or
                                          self.config.get('output_dir', 'sctempus_results'))
        self.data_dir = os.path.join(self.output_dir, 'data')
        self.checkpoint_dir = os.path.join(self.output_dir, 'checkpoints')
        self.results_dir = os.path.join(self.output_dir, 'results')
        self.figure_dir = os.path.join(self.output_dir, 'figures')

        # Max cells per type
        self.max_cells_per_type = self.config.get('max_cells_per_type', 5000)

        # Seed
        self.seed = self.config.get('seed', 42)

    def ensure_dirs(self):
        """Create all output directories."""
        for d in [self.data_dir, self.checkpoint_dir, self.results_dir,
                  self.figure_dir,
                  os.path.join(self.results_dir, 'model_performance'),
                  os.path.join(self.results_dir, 'gene_programs'),
                  os.path.join(self.results_dir, 'ablation'),
                  os.path.join(self.results_dir, 'velocity'),
                  os.path.join(self.results_dir, 'cell_communication')]:
            os.makedirs(d, exist_ok=True)

    def get_model_ready_path(self):
        """Return path to preprocessed h5ad."""
        return os.path.join(self.data_dir, 'model_ready.h5ad')

    def get_gene_list_path(self):
        """Return path to gene list CSV."""
        return os.path.join(self.data_dir, 'gene_list.csv')

    def __repr__(self):
        return (f"RunContext(target={self.target_column!r}, "
                f"cell_type={self.cell_type_column!r}, "
                f"output={self.output_dir!r})")
