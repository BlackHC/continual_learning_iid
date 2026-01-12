# Split MNIST Prototypes Experiments - Research Log

## 2026-01-12 - Prototype-Based Functional Regularization

**File**: `prototype_functional_reg_20260112.py`

**Purpose**: Test whether storing low-dimensional class prototypes (via PCA/eigenspace) and using them for functional regularization can reduce catastrophic forgetting in Split MNIST continual learning.

**Approach**:
1. Train MLPs on Split MNIST tasks sequentially (5 tasks, 2 classes each)
2. After each task, compute eigenspace for samples of each trained class:
   - Compute class mean and covariance via SVD
   - Take top K principal components (default K=10)
   - Store eigenvectors scaled by sqrt(eigenvalue) for N(0,I) sampling
   - Store residual variance (unexplained noise)
3. Before training on each new task (starting from task 2):
   - Generate artificial samples for all previously seen classes
   - Add isotropic noise based on residual variance
   - Capture model output probabilities on these samples
   - Add KL divergence regularization to preserve output distributions
   - Weight regularization by Bayesian evidence ratio: samples_before / (samples_before + samples_current)

**Bayesian Weighting Rationale**:
- If we've seen N_old samples before and see N_new samples now
- We want to weight the regularization by N_old / (N_old + N_new)
- This treats old evidence equally to new evidence
- As we see more new data, the regularization weight decreases appropriately

**Configuration**:
- Epochs per task: 2
- Batch size: 128
- Learning rate: 0.01 (SGD)
- Principal components (K): 10
- Prototype samples per class: 100
- Seeds: 3
- Architecture: SimpleMLP (400-200)

**Ablations**:
1. Visualization of generated samples vs real samples
2. Eigenvalue spectrum analysis (variance explained)
3. Number of prototype samples: [10, 50, 100, 200, 500]

**Expected Results**:
- Proto-Reg should outperform baseline (no regularization) on single-head
- Generated samples should look like blurry but recognizable digits
- More prototype samples should help up to a point (diminishing returns)
- Multi-head should be less affected (representations matter more than outputs)

**Results (mean ± std over 3 seeds)**:

| Method | Single-head | Multi-head |
|--------|-------------|------------|
| Baseline (no reg) | 19.3 ± 0.1% | 97.5 ± 0.3% |
| **Proto-Reg (K=10)** | **89.5 ± 0.3%** | **98.0 ± 0.1%** |
| Joint | 95.1 ± 0.1% | 99.3 ± 0.0% |

**Ablation (n_prototype_samples)**:

| N Samples | Single-head | Multi-head |
|-----------|-------------|------------|
| 10 | 79.5 ± 1.2% | 97.7 ± 0.1% |
| 50 | 89.0 ± 0.0% | 97.9 ± 0.0% |
| 100 | 89.4 ± 0.3% | 97.8 ± 0.1% |
| 200 | 89.7 ± 0.1% | 97.9 ± 0.1% |
| 500 | 90.1 ± 0.1% | 98.0 ± 0.0% |

**Variance Explained by 10 Components**:
- Class 0: 62.6%, Class 1: 76.3%
- Class 2: 51.7%, Class 3: 53.6%
- Class 4: 56.1%, Class 5: 55.3%
- Class 6: 59.5%, Class 7: 61.0%
- Class 8: 49.4%, Class 9: 58.5%

**Key Findings**:

1. **Proto-Reg achieves 89.5% vs 19.3% baseline** - 70 percentage point improvement!
2. **Only 5.6% below joint training** (95.1%) - very close to upper bound
3. **Generated samples are recognizable** - blurry but structurally correct digits
4. **50 samples per class is sufficient** - 89.0% vs 90.1% with 500 samples
5. **10 components explain 50-76% variance** - sufficient for functional regularization
6. **Forgetting reduced from ~80% to ~5%** - see forgetting curves in results plot
7. **Multi-head improves slightly** (97.5% → 98.0%) - regularization helps representations too

**Why It Works**:
- The eigenspace captures the main modes of variation within each class
- Generated samples lie on the class manifold (approximately)
- KL divergence regularization preserves decision boundaries
- Bayesian weighting prevents over-regularization as more tasks are seen

**Notes**:
- This is a form of "functional regularization" or "knowledge distillation" from past self
- Unlike EWC/SI which regularize parameters, this regularizes function behavior
- The eigenspace compression means we only store ~10*784*4 bytes per class vs full samples
- Key question: Does the low-dimensional approximation lose too much information?

**Plots**:

<img src="prototype_functional_reg_20260112_results.png" alt="Main comparison results showing baseline vs proto-reg vs joint training" style="max-width: 100%; height: auto;" />

<img src="prototype_functional_reg_20260112_generated_samples.png" alt="Real vs generated prototype samples for each digit class" style="max-width: 80%; height: auto;" />

<img src="prototype_functional_reg_20260112_eigenvalue_analysis.png" alt="Eigenvalue spectrum showing variance explained by components" style="max-width: 80%; height: auto;" />

<img src="prototype_functional_reg_20260112_ablation_samples.png" alt="Ablation study on number of prototype samples" style="max-width: 80%; height: auto;" />

---

## 2026-01-12 - Prototype Ablations (Noise and Real Samples)

**File**: `prototype_ablations_20260112.py`

**Purpose**: Additional ablations to understand:
1. Does residual noise help or hurt the prototype-generated samples?
2. How does prototype-based generation compare to storing real samples?

**Configuration**:
- Same as main experiment (2 epochs, lr=0.01, SGD, K=10 components)
- Seeds: 3

### Ablation 1: With vs Without Residual Noise

| Method | Single-head | Multi-head |
|--------|-------------|------------|
| Proto +noise | 89.5 ± 0.2% | 97.9 ± 0.1% |
| Proto -noise | 89.9 ± 0.1% | 98.0 ± 0.0% |

**Finding**: Residual noise makes essentially no difference. The eigenspace components alone are sufficient.

### Ablation 2: Real Sample Replay vs Prototype-Generated

| Method | Single-head | Multi-head |
|--------|-------------|------------|
| Real N=10 | 27.2 ± 0.4% | 97.7 ± 0.1% |
| Real N=50 | 38.9 ± 1.1% | 97.7 ± 0.1% |
| Real N=100 | 60.4 ± 0.4% | 97.9 ± 0.1% |
| **Proto N=10** | **80.2 ± 1.4%** | 97.7 ± 0.1% |
| Proto N=50 | 89.0 ± 0.0% | 97.9 ± 0.1% |
| Proto N=100 | 89.5 ± 0.2% | 97.9 ± 0.1% |

**Key Finding**: Prototype-generated samples MASSIVELY outperform real sample replay!
- At N=10: Proto 80.2% vs Real 27.2% (**3x better**)
- At N=50: Proto 89.0% vs Real 38.9% (**2.3x better**)
- At N=100: Proto 89.5% vs Real 60.4% (**1.5x better**)

**Why Prototypes Work Better Than Real Samples**:

1. **Centered around class mean**: Prototype samples are centered on the class centroid, making them more representative of the "average" class member
2. **Systematic variation coverage**: The eigenspace systematically captures the main modes of variation
3. **No idiosyncratic features**: Real samples may have outlier features that don't generalize
4. **Better regularization targets**: The prototype samples define a cleaner decision boundary

**Implications**:
- For functional regularization, generated prototype samples are more effective than stored real samples
- Even 10 prototype samples provide strong regularization (80.2%)
- The eigenspace representation is a highly efficient way to compress class information

**Plots**:

<img src="prototype_ablations_20260112_ablation_noise.png" alt="Ablation: with vs without residual noise" style="max-width: 80%; height: auto;" />

<img src="prototype_ablations_20260112_ablation_real_samples.png" alt="Comparison: real sample replay vs prototype-generated samples" style="max-width: 80%; height: auto;" />
