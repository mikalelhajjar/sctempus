"""
scTempus — Hierarchical multi-task deep learning for
single-cell transcriptomics.
"""

__version__ = "0.1.0"

from sctempus.context import RunContext
from sctempus.models.hierarchical_model import HierarchicalAgingModel
from sctempus.pipeline import run_pipeline
