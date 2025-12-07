# Curvature Exploration for Continual Learning

This document summarizes our exploration of loss landscape curvature and its implications for learning rate selection in continual learning settings.

## Motivation

From our theoretical analysis (see `lr_decay_multiple_datasets.md`), the forgetting dynamics in SGD are governed by the effective curvature `a` of the loss landscape. For a 1D quadratic loss L(θ) = (a/2)(θ - b)², the parameter update causes exponential decay:

```
θ_n → θ* at rate γ = (1 - ηa)
```

When training on sequential tasks, this same decay causes **catastrophic forgetting** of earlier data. The key formula for balanced continued training is:

```
η = (1 - w^{1/n}) / a
```

where:
- `η` = learning rate for new task
- `w` = desired weight retention for old data (e.g., 0.5 for equal weighting)
- `n` = number of training steps on new task
- `a` = effective curvature

**The critical question**: Can we estimate `a` cheaply, and does it stabilize enough to use this formula?

## Methods Explored

### 1. Hessian-Based Methods (curvature_analysis.py)

We implemented three approaches:

#### a) Maximum Eigenvalue (Sharpness)
Using power iteration to estimate λ_max of the Hessian:
```python
# Hessian-vector product via autograd
Hv = torch.autograd.grad(grads @ v, params, retain_graph=True)
# Iterate to find largest eigenvalue
```

**Pros**: Principled, measures worst-case curvature  
**Cons**: Expensive (requires multiple Hessian-vector products), high variance

#### b) Average Curvature (v^T H v)
Random direction curvature averaged over random vectors:
```python
avg_curvature = v^T H v  # for random unit vector v
```

**Pros**: More representative of typical directions  
**Cons**: Still requires Hessian computation

#### c) Gradient-Based Effective Curvature
A cheap proxy based on gradient norms:
```python
a_eff ≈ gradient_norm * scaling_factor
```

**Pros**: Very cheap, uses existing gradients  
**Cons**: Loose approximation

### 2. Online Estimation (curvature_online.py)

The key insight: we can estimate curvature directly from the training step we're already taking!

For each training step:
1. Compute loss and gradients (already done for training)
2. Record `||∇L||²` and `L_before`
3. Take SGD step
4. Recompute loss on same batch → `L_after`
5. Derive curvature from the discrepancy

**Theory**: For a quadratic loss with curvature `a`:
- Expected decrease: `ΔL ≈ η||∇L||² - (η²a/2)||∇L||²`
- Rearranging: `a ≈ 2(η||∇L||² - ΔL_actual) / (η²||∇L||²)`

**Implementation**:
```python
expected_decrease = lr * grad_norm_sq
actual_decrease = loss_before - loss_after
a_eff = 2 * (expected_decrease - actual_decrease) / (lr**2 * grad_norm_sq)
```

## Key Findings

### Single-Task Training

From training on full MNIST for 3 epochs:

| Metric | Early Training | Late Training |
|--------|---------------|---------------|
| Loss | ~2.3 | ~0.25 |
| Gradient Norm | ~50 | ~5 |
| Sharpness (λ_max) | ~500-1000 | ~100-200 |
| Online a_eff | ~6.6 ± 5.5 | ~12.8 ± 4.3 |
| CV (variability) | 0.84 | 0.34 |

**Key observation**: Curvature stabilizes significantly after initial training. The coefficient of variation drops from 0.84 to 0.34.

### Continual Learning (Split MNIST)

Training sequentially on 5 tasks (digit pairs 0-1, 2-3, 4-5, 6-7, 8-9):

**Curvature at task boundaries**:
- Sharpness spikes dramatically when switching tasks
- Gradient norms spike 10-100x
- Loss increases sharply

**Within-task behavior**:
- Curvature relatively stable within each task
- Tends to decrease as the model fits the current task

**Implication**: The assumption that curvature is stable across tasks is **not valid**. Task switches cause significant curvature changes.

### Online Estimation Results

Training for 3 epochs (~1400 steps) on MNIST:

```
Early training (steps 0-468):
  Mean a_eff:  6.55
  Std a_eff:   5.50
  CV:          0.84  ← High variance

Middle training (steps 469-937):
  Mean a_eff:  13.27
  Std a_eff:   4.01
  CV:          0.30  ← Stabilized

Late training (steps 938-1406):
  Mean a_eff:  12.77
  Std a_eff:   4.33
  CV:          0.34  ← Stable
```

**Advantages of online estimation**:
1. **Zero extra backward passes** - only one extra forward pass per step
2. **More samples** - every training step gives an estimate
3. **Representative** - measures actual training trajectory curvature
4. **Smoothable** - mini-batch noise averages out over ~50 steps

## Practical Implications

### For the LR Formula

Using late-training median `a ≈ 12.3` for MNIST with:
- `n = 100` steps on new task
- `w = 0.5` (equal weighting of old/new data)

```
γ = 0.5^(1/100) = 0.9931
η = (1 - γ) / a = 0.00693 / 12.3 ≈ 0.0006
```

Compare to typical training LR of 0.01 → need **~17x reduction**.

### Limitations

1. **Task boundary instability**: Curvature is NOT stable when switching tasks. The formula assumes stable curvature, which breaks down at task boundaries.

2. **Early training**: Curvature estimates are unreliable in early training (CV > 0.8). Need warmup before estimates are useful.

3. **Model dependence**: These numbers are specific to our simple MLP on MNIST. Larger models may have different curvature profiles.

### Recommendations

1. **Use online estimation** for efficiency - it's essentially free.

2. **Wait for warmup** - don't trust curvature estimates until loss has stabilized.

3. **Use running averages** - smooth over ~50 steps to reduce noise.

4. **Re-estimate at task boundaries** - don't assume curvature carries over.

5. **Consider adaptive methods** - the curvature changes suggest that fixed formulas may be insufficient; adaptive LR based on online curvature might work better.

## Files

- `curvature_analysis.py` - Comprehensive analysis with Hessian-based methods
- `curvature_online.py` - Lightweight online estimation during training
- `curvature_single_task.png` - Visualization of single-task curvature evolution
- `curvature_continual.png` - Visualization of curvature across task boundaries
- `curvature_online.png` - Online estimation results

## Per-Parameter Curvature Analysis

We extended the analysis to track per-parameter (diagonal Hessian) curvature.

### Key Finding: Layer-wise Curvature Hierarchy

From `per_param_curvature.py`:

| Layer | Mean Curvature | Retention Factor (γ) |
|-------|---------------|---------------------|
| First layer (net.0) | ~3.0 | 10⁻⁸ |
| Middle layer (net.2) | ~2.0 | 10⁻² |
| Output layer (net.4) | ~0.8 | 10⁻³ |

**Surprising result**: The **first layer forgets fastest** (highest curvature), not the output layer!

### Reconciling with Task Forgetting Observations

Earlier we observed that hidden representations retain task knowledge while the output layer gets overwritten. How to reconcile?

1. **Curvature determines decay rate** of perturbations (W_{t→T} kernel)
2. **Gradient magnitude determines update size** per step
3. The output layer receives DIRECT gradients from new task loss
4. Earlier layers receive ATTENUATED gradients (chain rule)

So: First layer forgets "random noise" fast, but also receives smaller task-specific updates. Output layer forgets slower but receives stronger task-specific updates → net effect is output layer changes more during task switches.

### Per-Parameter LR Adjustment

The theory suggests using per-parameter LR to equalize retention:

```python
η_i = (1 - γ_target^(1/n)) / h_i
```

where:
- `γ_target` = desired retention (e.g., 0.5)
- `n` = number of steps
- `h_i` = curvature for parameter i

This would give LOWER LR to high-curvature parameters (protect from forgetting) and HIGHER LR to low-curvature parameters (allow learning).

## Future Directions

1. **Adaptive LR from online curvature**: Use the running estimate of `a` to dynamically adjust LR during continued training.

2. **Task-specific curvature**: Track and store per-task curvature estimates for better task boundary handling.

3. **Per-parameter LR optimization**: Apply the per-parameter formula to equalize retention across layers.

4. **Larger models**: Test whether these findings scale to transformers and other modern architectures.

5. **Connection to EWC**: The Fisher Information (used in EWC) is related to curvature. Our online estimates might provide a cheaper alternative.

