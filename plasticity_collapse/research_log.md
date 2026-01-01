# Plasticity Collapse Research Log

This directory contains experiments investigating **plasticity collapse** — the phenomenon where neural networks lose their ability to learn new tasks or adapt to distribution shifts after training on specific data patterns.

---

## Key Findings Summary

### 1. Catastrophic Forgetting is Severe in Alternating Training
- When alternating between MNIST and CIFAR-10 training, networks exhibit **near-complete forgetting** of the non-active dataset
- MNIST accuracy drops from ~98% to ~10% (random) when training on CIFAR-10
- CIFAR-10 accuracy drops from ~80% to ~10% when training on MNIST
- Recovery is fast when returning to a previously learned task (within first permutation cycle)

### 2. Label Permutations Reveal Plasticity Decay
- After label permutation, networks relearn the new mappings
- Peak accuracy on trained datasets preserves across permutation cycles

### 4. Warmstart Can Hurt or Help Depending on Optimizer State
- Training on 50% data first, then continuing on 100% data:
  - **Keep optimizer state**: 90.7% TTA accuracy (worse than baseline)
  - **Reset optimizer state**: 93.7% TTA accuracy (matches or slightly beats baseline of 93.5%)
- Optimizer momentum/state accumulated on partial data can be detrimental when distribution shifts

---

## Experiments

### 2025-XX-XX - Warmstart Experiment: 50% → 100% Training

**File**: `warmstart_experiment.py`

**Purpose**: Test whether pre-training on a subset of data (warm start) helps or hurts final performance compared to training from scratch on full data. Also tests whether resetting optimizer state at the transition helps.

**Configuration**:
- Phase 1: Train on 50% of CIFAR-10 (random subset)
- Phase 2: Continue training on 100% of CIFAR-10
- Architecture: CIFAR-10 speedrun network (CifarNet with whitening, Muon optimizer)
- 3 runs per condition
- Batch size: 1536

**Results**:
| Condition | TTA Accuracy | Val Accuracy |
|-----------|-------------|--------------|
| Baseline (100% from scratch) | 93.5% ± 0.1% | — |
| Warmstart (keep optimizer) | 90.7% ± 0.2% | — |
| Warmstart (reset optimizer) | 93.7% ± 0.2% | — |

**Key Observations**:
- Keeping optimizer state from partial data training **hurts** final performance (-2.8%)
- Resetting optimizer state recovers performance to match baseline
- The momentum buffers accumulated during 50% training become stale/misaligned when full dataset is introduced
- Training curves show that warmstart with kept optimizer has higher loss and lower accuracy throughout phase 2

**Plots**: `warmstart_results.png`, `warmstart_training_curves.png`

**Notes**:
- This finding has implications for curriculum learning and data augmentation schedules
- Suggests that optimizer state should be reset (or decayed) when training distribution changes significantly
- The Muon optimizer's Newton-Schulz orthogonalization may be particularly sensitive to momentum state

---

### 2025-XX-XX - Plasticity Collapse V2: Speedrun Architecture

**File**: `plasticity_collapse_experiment_v2.py`

**Purpose**: Test plasticity collapse with a modern CIFAR-10 speedrun architecture, including data whitening, SiLU activations, and the Muon optimizer with Newton-Schulz orthogonalization.

**Configuration**:
- N=20 epochs per switch (between MNIST and CIFAR-10)
- K=2 switches per permutation cycle
- M=2 permutation cycles total
- Optimizers: SGD (lr=0.1), Muon (lr=0.02)
- Batch size: 512
- Data whitening enabled
- Data augmentation enabled

**Results**:
- Both SGD and Muon show similar forgetting patterns
- Muon converges faster initially on CIFAR-10 (~85% vs SGD's ~80%)
- After label permutation, both drop to near-random and recover
- Muon maintains ~100% on MNIST, ~85% on CIFAR-10 in final permutation cycle
- SGD ends at ~100% MNIST, ~90% CIFAR-10

**Key Observations**:
- Whitening layer helps with CIFAR-10 performance but doesn't prevent catastrophic forgetting
- Muon's orthogonalized gradients don't appear to help with plasticity in continual learning
- The speedrun architecture is highly effective at recovering performance quickly when switching back to a dataset

**Plots**: `plasticity_collapse_v2_results.png`, `plasticity_analysis_v2.png`

---

### 2025-XX-XX - Plasticity Collapse V1: Baseline Alternating Training

**File**: `plasticity_collapse_experiment.py`

**Purpose**: Establish baseline for plasticity collapse phenomenon by alternating training between MNIST and CIFAR-10 with periodic label permutations. Compare SGD vs Adam optimizers.

**Configuration**:
- N=15 epochs per switch
- K=4 switches per permutation cycle
- M=3 permutation cycles total
- ResNet-style unified architecture (handles both 1-channel and 3-channel inputs)
- Optimizers: SGD (lr=0.01, momentum=0.9), Adam (lr=0.001)
- Batch size: 128

**Results**:
- **MNIST Accuracy**: 
  - Peaks at ~98% during MNIST training phases
  - Drops to ~10% during CIFAR-10 training phases
  - Maintains similar peak across permutation cycles
- **CIFAR-10 Accuracy**:
  - Peaks at ~75-80% during CIFAR-10 training phases
  - Drops to ~10% during MNIST training phases
  - SGD shows more variability in peaks

**Key Observations**:
- Complete catastrophic forgetting when switching datasets
- Both optimizers exhibit similar forgetting patterns
- SGD shows more oscillation in the accuracy change per phase plot
- Adam appears slightly more stable but doesn't prevent forgetting
- Plasticity (ability to relearn after permutation) is preserved in early cycles but shows signs of decay (unclear tbh!!)

**Plots**: `plasticity_collapse_results.png`, `plasticity_analysis.png`

**Notes**:
- The saw-tooth pattern in accuracy is characteristic of catastrophic forgetting
- Interesting that networks can recover quickly — suggests forgetting is more about interference than permanent weight damage
- Label permutation introduces a harder adaptation challenge than dataset switching alone

---

### 2025-XX-XX - Channel Masking Plasticity Experiment (V3)

**File**: `plasticity_collapse_experiment_v3.py`

**Purpose**: Explore plasticity through progressive channel exposure on CIFAR-10. Hypothesis: Does progressive training (R→G→B→RG→RB→GB→RGB) affect learning compared to training on full RGB?

**Configuration**:
- Channel schedule: R → G → B → RG → RB → GB → RGB (7 phases)
- Epochs per phase: 10
- Comparison: Progressive schedule vs Baseline (RGB throughout)
- Optimizers: SGD, Adam, Muon
- Batch size: 512
- No whitening (interferes with channel masking)
- Data augmentation enabled

**Expected Results** (experiment designed but may not have been run based on available plots):
- Progressive training may show slower initial learning (less information in single channels)
- Final RGB accuracy comparison reveals whether progressive exposure helps or hurts
- Per-phase accuracy changes show how much each channel combination contributes

**Notes**:
- This experiment tests a different form of "plasticity" — adaptation to increasing input complexity
- May be relevant to curriculum learning strategies
- Channel masking zeros out inactive channels, so network must learn from partial information

---

## Architecture Details

### ResNetUnified (V1)
- Unified ResNet that handles both MNIST (1×28×28) and CIFAR-10 (3×32×32)
- Normalizes inputs to 3×32×32 internally
- 3 residual blocks: 16→32→64 channels
- Single linear head for 10 classes

### SpeedrunNet (V2/V3)
- Based on CIFAR-10 speedrun techniques
- Whitening layer (2×2 patches → 12 channels) for input decorrelation
- Conv blocks: 64→128→256→256 channels
- SiLU activations instead of ReLU
- Global max pooling
- Supports torch.compile and AMP (FP16) on CUDA

### CifarNet (Warmstart)
- Production speedrun architecture
- Dirac initialization for convolutions
- BatchNorm with custom momentum (0.5566)
- Muon optimizer with progressive norm frequency

---

## Optimizer Implementations

### Muon Optimizer
Custom optimizer implementing Newton-Schulz orthogonalization:
1. Apply momentum to gradients
2. For 4D tensors (conv weights), orthogonalize using 5 Newton-Schulz iterations
3. This makes gradient updates more isotropic/uniform across directions
4. Helps with training stability and speed in speedrun architectures

**Key parameters**:
- lr: 0.02-0.08 (higher than typical SGD)
- momentum: 0.88-0.95
- Nesterov momentum: True
- Newton-Schulz steps: 3-5

---

## Implications for Continual Learning

1. **Catastrophic forgetting is near-total** in standard networks alternating between distinct datasets
2. **Recovery is fast** when returning to a previously learned dataset (suggesting representations aren't destroyed, just obscured by new learning)
3. **Optimizer state matters** — momentum accumulated on one distribution can hurt performance when distribution shifts
4. **Label permutations are harder** than dataset switches — requires learning new output mappings, not just new features
5. **Modern optimizers (Muon) don't inherently solve** the plasticity/forgetting trade-off

---

## Future Directions

- [ ] Test elastic weight consolidation (EWC) or similar regularization
- [ ] Experiment with multi-head architectures (separate heads per task)
- [ ] Investigate whether orthogonal gradient updates (Muon-style) can be adapted for continual learning
- [ ] Test progressive channel exposure hypothesis with full runs
- [ ] Study optimizer state reset/decay strategies at distribution shift boundaries
