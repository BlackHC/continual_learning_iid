---
globs:
alwaysApply: false
---
# ML Experiment Guidelines

## File Organization

### Single-File Experiments
- **Keep everything in one tight file**: All imports, data loading, model definitions, training loops, visualization functions, and main execution should be in a single Python file.
- Avoid splitting into multiple modules unless absolutely necessary for code reuse across experiments.
- The goal is self-contained, reproducible experiments that can be easily shared and understood.

### File Naming
- Use descriptive, lowercase names with underscores: `experiment_description_datetime.py`
- Format: `{experiment_type}_{specific_description}_{YYYYMMDD_HHMMSS}.py`
- Examples:
  - `plasticity_collapse_channel_masking_20250115_143022.py`
  - `curvature_analysis_hessian_20250115_143022.py`
  - `mnist_continual_improved_20250115_143022.py`
- For iterative versions, prefer datetime suffixes over `_v2`, `_v3` suffixes to avoid confusion.

### Directory Structure
- Place experiment files in thematic directories that reflect the research area:
  - `plasticity_collapse/` - plasticity and collapse experiments
  - `curvature/` - curvature analysis experiments
  - `splitmnist/` - MNIST continual learning experiments
  - `toy/` - toy/simplified experiments
  - `adversarial_pyramid/` - adversarial experiments
  - Create new directories as needed for new research themes
- Each directory should contain:
  - Experiment Python files (with datetime suffixes)
  - Generated plots/images (`.png`, `.gif`, etc.)
  - A `research_log.md` file (see below)

## Wandb Integration

### Optional Wandb Usage
- Make wandb optional with graceful fallback:
```python
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None
```

### Wandb Configuration
- Use a configuration dataclass with wandb settings:
```python
@dataclass
class ExperimentConfig:
    # ... other config ...
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None
```

### Wandb Initialization
- Initialize wandb at the start of the main experiment function:
```python
wandb_run = None
if config.use_wandb and WANDB_AVAILABLE:
    wandb_run = wandb.init(
        project=config.wandb_project,
        entity=config.wandb_entity,
        config={...},  # Log all hyperparameters
    )
    print(f"Wandb run: {wandb_run.url}")
```

### Wandb Logging
- Log metrics during training: `wandb_run.log({"metric_name": value})`
- Log plots/images after saving them locally (see Plot Management below)
- Always call `wandb_run.finish()` at the end of the experiment

## Plot Management

### Saving Plots
- Save all plots in the same directory as the experiment file
- Use descriptive filenames with datetime prefix matching the experiment file: `{YYYYMMDD_HHMMSS}_{description}.png`
- Extract the datetime from the experiment filename (format: `{experiment_type}_{description}_{YYYYMMDD_HHMMSS}.py`)
- Use `Path(__file__).parent` to get the experiment directory:
```python
from pathlib import Path
import re

# Extract datetime from filename (e.g., "experiment_20250115_143022.py" -> "20250115_143022")
experiment_file = Path(__file__).stem  # Gets filename without .py extension
datetime_match = re.search(r'(\d{8}_\d{6})$', experiment_file)
datetime_prefix = datetime_match.group(1) if datetime_match else "unknown"

output_dir = Path(__file__).parent
plot_path = output_dir / f'{datetime_prefix}_experiment_results.png'
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Saved: {plot_path}")
plt.close()  # Always close figures to free memory
```

### Uploading to Wandb
- After saving a plot locally, upload it to wandb:
```python
if wandb_run is not None:
    wandb_run.log({
        "plot_name": wandb.Image(str(plot_path)),
    })
```
- Upload all plots at the end of the experiment, before calling `wandb_run.finish()`

## Research Log Management

### Research Log File
- Each thematic directory should have a `research_log.md` file
- This file tracks all experiments in that directory with dated entries

### Log Entry Format
- Each entry should follow this structure:
```markdown
## YYYY-MM-DD HH:MM - Experiment Name

**File**: `experiment_name_YYYYMMDD_HHMMSS.py`

**Purpose**: Brief description of what this experiment tests or explores.

**Configuration**:
- Key hyperparameters and settings
- Dataset/conditions used

**Results**:
- Summary of findings
- Key metrics/observations
- Plots generated (list filenames)

**Notes**:
- Any observations, issues, or follow-up ideas
- Links to related experiments or papers
```

### Log Maintenance
- Add a new entry to `research_log.md` when creating a new experiment
- Update the entry with results after running the experiment
- Keep entries in reverse chronological order (newest first)
- Reference the exact filename with datetime suffix

### Example Log Entry
```markdown
## 2025-01-15 14:30 - Channel Masking Plasticity Analysis

**File**: `plasticity_collapse_channel_masking_20250115_143022.py`

**Purpose**: Test whether progressive channel exposure (R → G → B → RGB) affects network plasticity compared to direct RGB training.

**Configuration**:
- Epochs per phase: 10
- Channel schedule: R → G → B → RG → RB → GB → RGB
- Optimizers: SGD, Adam, Muon
- Batch size: 512

**Results**:
- Progressive training shows slower initial learning but comparable final accuracy
- Muon optimizer maintains better plasticity across channel transitions
- Plots: `plasticity_collapse_channel_masking_20250115_143022_results.png`, `plasticity_collapse_channel_masking_20250115_143022_analysis.png`

**Notes**:
- Interesting: RGB accuracy plateaus earlier in progressive condition
- Follow-up: Test with different channel order permutations
```

## Code Structure Template

When creating a new experiment, follow this structure:

```python
"""
Experiment Title: Brief Description

More detailed explanation of what this experiment does,
the hypothesis being tested, and key experimental conditions.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
# ... other imports ...

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the experiment."""
    # Hyperparameters
    # ...
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None


# =============================================================================
# Device Management
# =============================================================================

def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# =============================================================================
# Model/Data/Training Functions
# =============================================================================

# All model definitions, data loading, training functions here


# =============================================================================
# Visualization
# =============================================================================

def get_datetime_prefix() -> str:
    """Extract datetime prefix from experiment filename."""
    import re
    experiment_file = Path(__file__).stem  # Gets filename without .py extension
    datetime_match = re.search(r'(\d{8}_\d{6})$', experiment_file)
    return datetime_match.group(1) if datetime_match else "unknown"

def visualize_results(...):
    """Create and save visualization plots."""
    datetime_prefix = get_datetime_prefix()
    # Create plots
    # Save to output_dir with datetime prefix: f'{datetime_prefix}_plot_name.png'
    # Return paths for wandb upload


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete experiment."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(...)
    
    # Run experiment
    # ...
    
    # Create visualizations
    plot_paths = visualize_results(...)
    
    # Upload to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()
```

## Best Practices

1. **Reproducibility**: Set random seeds at the start of experiments
2. **Device Management**: Support CUDA, MPS (Apple Silicon), and CPU with proper fallback:
```python
def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
```
3. **Progress Tracking**: Use tqdm for training loops, print key metrics periodically
4. **Error Handling**: Handle wandb gracefully, don't let missing wandb break experiments
5. **Memory Management**: Close matplotlib figures, clear CUDA/MPS cache when appropriate:
```python
if device.type == 'cuda':
    torch.cuda.empty_cache()
elif device.type == 'mps':
    torch.mps.empty_cache()
```
6. **Documentation**: Include docstrings for all functions, especially public APIs
7. **Type Hints**: Use type hints for function signatures and dataclass fields

## Dependencies

- Prefer using `uv` for running/installing dependencies: `uv run python script.py`
- Keep dependencies minimal and document any non-standard requirements in the file header

