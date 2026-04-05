# Research Log - Timescales

## 2026-01-01 14:00 - Initial Timescale & Structure Experiment

**File**: `timescale_structured_experiment_20260101.py`

**Purpose**: Test the hypothesis that combining "Ordered Dropout" (Matryoshka-style structure) with "Timescale Learning Rates" (Fast/Slow weights) can improve continual learning.

**Hypothesis**:
- **Ordered Dropout**: Forces lower-index neurons to be "core" features by randomly truncating the tail during training.
- **Timescale LR**: By assigning a *slower* learning rate to these "core" neurons (low indices) and a *faster* learning rate to the "tail" neurons (high indices), we might achieve a balance where core features are stable (preventing catastrophic forgetting) while tail features are plastic (learning new tasks).

**Configuration**:
- **Task**: Split-MNIST (5 tasks)
- **Model**: MLP (2x400 hidden)
- **Conditions**:
    1. Baseline (Constant LR, No/Random Dropout)
    2. Timescale Only (Growth/Decay LR)
    3. Ordered Dropout Only
    4. Combined (Ordered Dropout + Growth LR)

**Usage**:
```bash
uv run python timescales/timescale_structured_experiment_20260101.py --mode growth --dropout ordered --scale-min 0.1 --scale-max 10.0
```

## Results Update

We ran three variants on Split-MNIST (5 tasks):

1. **Baseline**: Constant LR, No Dropout.
   - Final Task-Inc Accuracy: **70.5%**
   - Catastrophic Forgetting (Class-Inc): Yes (Final Acc ~20%)

2. **Timescale Only**: Growth LR (0.1 -> 10.0), No Dropout.
   - Final Task-Inc Accuracy: **69.4%**
   - Performance comparable to baseline. Variable LR alone does not enforce stability.

3. **Combined**: Growth LR (0.1 -> 3.0) + Ordered Dropout (p=0.2).
   - Final Task-Inc Accuracy: **65.9%**
   - Ordered Dropout appears to hurt stability, possibly by forcing the network to rely on the "Core" (slow) features which are then overwritten, or by reducing effective capacity.

**Conclusion**: 
Simply assigning different learning rates to different neurons (Timescale) or enforcing a Matryoshka-like structure (Ordered Dropout) does not automatically solve continual learning. The "Slow" weights still drift enough to forget, or the "Fast" weights are not sufficient to solve new tasks independently.
