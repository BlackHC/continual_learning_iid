# Split MNIST Prototypes Experiments - Research Log

## 2026-01-12 - BCE Loss Scaling Fix: Matching CE Performance

**File**: `prototype_bce_functional_reg_20260112.py`

**Purpose**: Fix the BCE gradient magnitude mismatch that caused BCE to require ~8x more epochs than CE. Key insight from ChatGPT: `reduction="mean"` in BCE averages over batch × classes, making gradients ~C times smaller.

**The Problem**:

BCE with `reduction="mean"` averages over batch × classes (B×C), while CE averages only over batch (B). With 10 classes:
- BCE gradients are ~10x smaller than CE gradients
- This explained why BCE needed 8-16 epochs vs CE's 2 epochs

Additionally, each sample contributes 10 loss terms (1 positive + 9 negatives), creating a strong negative-class dominance that pushes logits downward.

**The Fix**:

Scale BCE loss by number of classes:
```python
# Training loss
bce_loss = F.binary_cross_entropy_with_logits(logits, y_onehot) * num_classes

# Regularization loss (MUST also scale!)
bce_reg = F.binary_cross_entropy(current_probs, target_probs, reduction='mean') * num_classes
```

**Critical**: Both training AND regularization losses must be scaled. Initially only scaling training loss made things worse (90.4% → 71.7%) because regularization became relatively weaker.

**Results (2 epochs, mean ± std over 3 seeds)**:

| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Baseline | 19.3 ± 0.1% | 97.1 ± 0.1% |
| **BCE Proto-Reg (scaled)** | **90.4 ± 0.2%** | **98.2 ± 0.1%** |
| Joint BCE | 95.5 ± 0.0% | 99.3 ± 0.0% |

**Comparison: BCE Scaled vs Unscaled vs CE**:

| Method | 2 epochs |
|--------|----------|
| CE Proto-Reg | 89.9 ± 0.1% |
| **BCE Proto-Reg (scaled ×10)** | **90.4 ± 0.2%** |
| BCE Proto-Reg (unscaled) | 62.2% |

**Key Findings**:

1. **Scaled BCE now matches CE at 2 epochs!** 90.4% vs 89.9% - virtually identical
2. **The ~10x gradient difference fully explains the epoch gap**: BCE needed 16 epochs unscaled → 2 epochs scaled
3. **Both losses must be scaled**: Scaling only training loss breaks the training-regularization balance
4. **BCE slightly outperforms CE**: 90.4% vs 89.9% - possibly because BCE's independent class outputs provide more explicit regularization targets

**Why This Matters**:

- BCE-based continual learning is now computationally equivalent to CE
- No fundamental disadvantage to using BCE for single-label classification
- Opens door for BCE-based methods in multi-label and open-set scenarios without epoch penalty

**Plots**:

<img src="prototype_bce_functional_reg_20260112_results.png" alt="BCE scaled results at 2 epochs" style="max-width: 100%; height: auto;" />

---

## 2026-01-12 - CE Prototype Regularization: Epochs Ablation

**File**: `prototype_functional_reg_20260112.py`

**Purpose**: Test how the number of epochs per task affects CE prototype-based functional regularization, and compare with BCE version which required more epochs.

**Configuration**:
- Epochs per task: [2, 4, 8]
- Batch size: 128
- Learning rate: 0.01 (SGD)
- Principal components (K): 10
- Prototype samples per class: 100
- Residual noise: False
- Seeds: 3
- Architecture: SimpleMLP (400-200)

**Results (mean ± std over 3 seeds)**:

| Epochs | Single-head | Multi-head |
|--------|-------------|------------|
| 2 | 89.9 ± 0.1% | 98.0 ± 0.0% |
| 4 | 90.6 ± 0.3% | 98.5 ± 0.0% |
| 8 | 90.3 ± 0.2% | 98.7 ± 0.0% |

**Comparison with BCE Version**:

| Loss | 2 epochs | 4 epochs | 8 epochs |
|------|----------|----------|----------|
| CE | 89.9% | **90.6%** | 90.3% |
| BCE | 62.2% | 80.5% | 87.5% |

**Key Findings**:

1. **CE is highly efficient**: Achieves 89.9% at just 2 epochs, near-optimal
2. **Diminishing returns after 4 epochs**: Single-head peaks at 90.6% (4 epochs), slight drop to 90.3% at 8 epochs
3. **Multi-head continues improving**: 98.0% → 98.5% → 98.7% with more epochs
4. **CE vs BCE gap**: At 2 epochs, CE is 28 percentage points ahead (89.9% vs 62.2%)
5. **BCE catches up slowly**: Even at 8 epochs, BCE (87.5%) is still below CE at 2 epochs (89.9%)

**Why CE is More Efficient**:

1. **Softmax competition**: CE with softmax creates implicit competition between classes - if one class probability increases, others must decrease. This acts as a strong regularization signal.

2. **Full distribution preservation**: KL divergence on softmax preserves the entire probability distribution, including relative rankings between classes.

3. **Implicit "unseen class" constraint**: When regularizing with softmax probs that sum to 1, unseen classes are implicitly constrained to have low probability (no separate regularization needed).

**Implications**:
- For standard classification with CE, 2 epochs per task is sufficient
- Additional epochs help multi-head accuracy but not single-head
- BCE-based approaches need ~4x more training to approach CE performance

**Plots**:

<img src="prototype_functional_reg_20260112_ablation_epochs.png" alt="CE epochs ablation showing diminishing returns" style="max-width: 80%; height: auto;" />

---

## 2026-01-12 - BCE Prototype Functional Regularization (Unscaled - Superseded)

**File**: `prototype_bce_functional_reg_20260112.py`

**Note**: This experiment used unscaled BCE loss, requiring 8-16x more epochs than CE. See "BCE Loss Scaling Fix" entry above for the corrected version that matches CE performance at 2 epochs.

**Purpose**: Test whether BCE (Binary Cross-Entropy) loss with a modified regularization strategy can work for continual learning. The key idea: for functional regularization on prototype samples, use 0 as the target for classes that were *unseen* when the targets were captured.

**Motivation**:
- BCE treats each class output independently (via sigmoid), unlike CE which creates competition via softmax
- For old class prototypes, we want: (1) preserve predictions on seen classes, (2) prevent new classes from activating
- Setting target=0 for unseen classes says "old samples shouldn't trigger new class outputs"

**Approach**:
1. Train with BCE loss (each class is independent binary classification)
2. After each task, capture sigmoid probabilities on prototype samples
3. For regularization during next task:
   - Seen classes (at capture time): use captured sigmoid probs as targets
   - Unseen classes: use 0 as target

**Configuration**:
- Epochs per task: [2, 4, 8, 16] (tested progression)
- Batch size: 128
- Learning rate: 0.01 (SGD)
- Principal components (K): 10
- Prototype samples per class: 100
- Residual noise: False
- Seeds: 3
- Architecture: SimpleMLP (400-200)

**Results (16 epochs, mean ± std over 3 seeds)**:

| Method | Single-head | Multi-head |
|--------|-------------|------------|
| BCE Baseline | 19.3 ± 0.0% | 97.2 ± 0.1% |
| **BCE Proto-Reg (K=10)** | **90.0 ± 0.1%** | **98.1 ± 0.0%** |
| Joint BCE | 94.9 ± 0.0% | 99.2 ± 0.0% |

**Epochs Scaling (BCE Proto-Reg)**:

| Epochs | Single-head | Multi-head |
|--------|-------------|------------|
| 2 | 62.2% | 95.3% |
| 4 | 80.5% | 96.1% |
| 8 | 87.5% | 97.3% |
| **16** | **90.0%** | **98.1%** |

**Comparison: BCE vs CE**

| Epochs | BCE | CE |
|--------|-----|-----|
| 2 | 62.2% | **89.9%** |
| 4 | 80.5% | **90.6%** |
| 8 | 87.5% | 90.3% |
| 16 | **90.0%** | (not tested) |

**Key Finding**: BCE needs **8x more epochs** (16 vs 2) to match CE performance!

**Final Task Accuracies (seed 3, 8 epochs)**:
- T1: 97.0%, T2: 85.8%, T3: 82.0%, T4: 90.4%, T5: 80.9%

**Key Findings**:

1. **BCE with "0 for unseen" works** - achieves 87.5% vs 19.1% baseline (68 percentage point improvement)
2. **BCE needs more epochs than CE** - 8 epochs for BCE vs 2 epochs for CE to reach similar accuracy
3. **Gap to joint is similar** - both BCE and CE achieve ~5.5% below their respective joint training upper bounds
4. **Task 1 preserved excellently** - ~97% accuracy maintained throughout all tasks

**Why BCE Needs More Epochs**:

1. **No softmax competition**: BCE sigmoid outputs are independent, so there's no implicit competition between classes. CE softmax automatically reduces other class probabilities when one increases.

2. **Weaker regularization signal**: Setting unseen classes to 0 prevents false positives but doesn't *explicitly* preserve the ranking/confidence of seen classes. CE's KL divergence on the full softmax distribution implicitly preserves relative rankings.

3. **Slower convergence**: Without inter-class competition, the model needs more gradient updates to learn the same decision boundaries.

**Implications**:
- BCE-based continual learning is viable with prototype functional regularization
- The "0 for unseen classes" strategy effectively prevents new classes from stealing representations
- For applications requiring independent class outputs (multi-label, open-set), BCE may be preferable despite needing more training

**Plots**:

<img src="prototype_bce_functional_reg_20260112_results.png" alt="BCE prototype regularization results" style="max-width: 100%; height: auto;" />

<img src="prototype_bce_functional_reg_20260112_generated_samples.png" alt="Generated prototype samples for BCE experiment" style="max-width: 80%; height: auto;" />

---

## 2026-01-12 - Prototype-Only Training Ablation

**File**: `ablations/prototype_only_training_20260112.py`

**Purpose**: Test how well models can learn from prototype-generated samples alone (no real training data), varying the number of PCA components (K) and samples per class (N). Compare against training on N real samples per class.

**Key Question**: Is the eigenspace a good compression of class information for training?

**Configuration**:
- Optimizer: Adam (lr=0.001)
- Training steps: ~500 (scaled inversely with N)
- K (components): [0, 1, 2, 5, 10, 20, 50]
- N (samples/class): [10, 20, 50, 100, 200, 500]
- Seeds: 3
- Architecture: SimpleMLP (400-200)

**Results - Prototype Training (K × N)**:

| K | N=10 | N=20 | N=50 | N=100 | N=200 | N=500 |
|---|------|------|------|-------|-------|-------|
| **0*** | **79.1** | 79.2 | 78.7 | 78.3 | 78.1 | 78.5 |
| 1 | 81.6 | 82.2 | 82.7 | 82.8 | 82.9 | 83.0 |
| 2 | 82.8 | 85.0 | 85.4 | 85.0 | 85.1 | 84.7 |
| 5 | 82.1 | 86.2 | 87.9 | 88.4 | 88.3 | 88.2 |
| 10 | 79.0 | 85.4 | 88.3 | 89.7 | 90.0 | 90.2 |
| 20 | 77.5 | 83.8 | 87.9 | 90.3 | 91.0 | 91.9 |
| 50 | 75.2 | 83.2 | 87.4 | 88.9 | 90.9 | 92.3 |

*K=0 means mean only (no variation)*

**Results - Real Sample Training Baseline**:

| N | Real Samples |
|---|--------------|
| 10 | 75.3 ± 1.4% |
| 20 | 81.5 ± 0.5% |
| 50 | 87.6 ± 0.7% |
| 100 | 90.6 ± 0.3% |
| 200 | 92.4 ± 0.3% |
| 500 | 94.7 ± 0.1% |

**Key Findings**:

1. **K=0 (mean only) achieves ~79% accuracy!** Training on just the 10 class means (repeated N times with noise) gets nearly 80% accuracy regardless of N. This is remarkable.

2. **Prototypes BEAT real samples at low N**:
   - N=10: Proto K=0 gets 79.1% vs Real 75.3% (+3.8%)
   - N=20: Proto K=5 gets 86.2% vs Real 81.5% (+4.7%)
   - This suggests prototypes provide better regularization in low-sample regimes

3. **Real samples catch up at high N**:
   - N=100: Real 90.6% vs Proto K=20 90.3% (tie)
   - N=500: Real 94.7% vs Proto K=50 92.3% (-2.4%)

4. **Too many components with too few samples hurts**:
   - At N=10: K=0 (79.1%) > K=50 (75.2%)
   - High K with low N leads to overfitting on generated samples

5. **Sweet spot around K=5-10 for low N**:
   - Captures main variation without overfitting
   - K=5, N=50: 87.9% (near optimal for that N)

**Why Prototypes Beat Real at Low N**:
- **Centered on class mean**: More representative than random outliers
- **Systematic variation**: Covers main modes of variation efficiently
- **Better generalization**: Less prone to overfitting on idiosyncratic features
- **Acts as regularization**: The low-dimensional structure prevents memorization

**Implications**:
- For very low-sample regimes, prototype-generated samples are BETTER than real samples
- Even the mean alone (K=0) provides a strong training signal
- This validates the eigenspace as an efficient compression of class information

**Plots**:

<img src="ablations/prototype_only_training_20260112_heatmap_proto.png" alt="Heatmap of prototype training accuracy vs K and N" style="max-width: 100%; height: auto;" />

<img src="ablations/prototype_only_training_20260112_comparison.png" alt="Comparison curves: prototype vs real sample training" style="max-width: 100%; height: auto;" />

<img src="ablations/prototype_only_training_20260112_mean_only.png" alt="Mean-only (K=0) training vs real samples" style="max-width: 80%; height: auto;" />

---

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
