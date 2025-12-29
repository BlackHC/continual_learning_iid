"""
Plasticity Collapse Experiment Module.

Investigates whether neural networks lose their ability to learn new tasks
when trained on alternating datasets with periodic label permutations.
"""

from .plasticity_collapse_experiment import (
    ExperimentConfig,
    TrainingHistory,
    ResNetUnified,
    PermutedLabelDataset,
    run_full_experiment,
    run_experiment_with_optimizer,
)

__all__ = [
    'ExperimentConfig',
    'TrainingHistory',
    'ResNetUnified',
    'PermutedLabelDataset',
    'run_full_experiment',
    'run_experiment_with_optimizer',
]

