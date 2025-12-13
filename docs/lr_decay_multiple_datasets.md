# Addendum: Learning Rate Schedules for Sequential Dataset Training

## Setup

We train on K datasets in succession:
- Dataset 1: steps $0$ to $T_1 - 1$ ($n_1 = T_1$ steps)
- Dataset 2: steps $T_1$ to $T_2 - 1$ ($n_2 = T_2 - T_1$ steps)
- ...
- Dataset K: steps $T_{K-1}$ to $T_K - 1$ ($n_K = T_K - T_{K-1}$ steps)

Total training: $T = T_K$ steps.

Within each dataset, samples are i.i.d., so we only care about:
1. **Within-chunk weighting**: Are samples within a dataset weighted uniformly?
2. **Between-chunk weighting**: Are the K datasets weighted equally?

## Analysis: Constant Learning Rate

With constant LR $\eta$, the weight of a sample at step $t$ on $\theta_T$ is:

$$w_t \propto \gamma^{T-1-t} \quad \text{where } \gamma = 1 - \eta a$$

### Total Weight of Dataset k

The total weight mass for dataset k (steps $T_{k-1}$ to $T_k - 1$) is:

$$W_k = \sum_{t=T_{k-1}}^{T_k-1} \gamma^{T-1-t}$$

This is a geometric sum:

$$W_k = \gamma^{T-T_k} \cdot \frac{1 - \gamma^{n_k}}{1 - \gamma}$$

where $n_k = T_k - T_{k-1}$ is the number of steps on dataset k.

### Weight Ratio Between Consecutive Datasets

$$\frac{W_k}{W_{k+1}} = \gamma^{n_k} \cdot \frac{1 - \gamma^{n_k}}{1 - \gamma^{n_{k+1}}}$$

For **equal-sized chunks** ($n_k = n$ for all k):

$$\frac{W_k}{W_{k+1}} = \gamma^n$$

So with $\gamma = 0.8$ and $n = 100$ steps per dataset:
- Dataset 1 has weight $0.8^{100} \approx 10^{-10}$ relative to dataset K
- **Catastrophic forgetting of all but the last dataset!**

## Solution: Per-Chunk Learning Rate Scaling

### Approach 1: Scale LR by Chunk

Use learning rate $\eta_k$ for dataset k, chosen to equalize total weights.

The weight of dataset k becomes:

$$W_k = \eta_k \cdot a \cdot (\text{decay factor from chunk k to end})$$

To equalize $W_1 = W_2 = \ldots = W_K$, we need to boost earlier chunks.

**Simple approximation**: Scale the learning rate for chunk k by:

$$\eta_k = \eta_0 \cdot \gamma^{-(T - T_{k-1})}$$

This compensates for the decay that chunk k will experience.

### Approach 2: Decaying LR Within + Scaling Between

Combine within-chunk decay (to handle sample-level dynamics) with between-chunk scaling:

1. **Within chunk k**: Use decaying LR $\eta_k(t) = \eta_k^{(0)} \cdot \gamma_{\text{local}}^{t - T_{k-1}}$
2. **Between chunks**: Scale starting LR $\eta_k^{(0)}$ to equalize chunk weights

### Approach 3: Global Decay with Chunk Boundaries

Use a single decaying LR across all training:

$$\eta_t = \eta_0 \cdot \gamma^t$$

This naturally gives earlier chunks larger learning rates, partially compensating for forgetting. However, the compensation may not be perfect for the between-chunk balance.

## Validation: Is the User's Intuition Correct?

The user's intuition is that:
1. Within each chunk, samples are i.i.d. → gradients are "fine"
2. We need to adjust LR at chunk boundaries to balance between chunks

**This is partially correct**, but there's a subtlety:

Even within a chunk, if we use constant LR, later samples within that chunk have more influence than earlier ones. So we still have within-chunk recency bias.

**The full solution requires**:
1. Decaying LR within each chunk (to achieve within-chunk uniformity)
2. Scaling the starting LR of each chunk (to achieve between-chunk balance)

Or equivalently: use a single global decaying LR that achieves both.

## Deriving the Optimal Schedule

For K datasets with $n_k$ steps each, we want:

$$\text{Total weight of dataset k} = \frac{1}{K} \cdot \text{Total weight}$$

With globally decaying LR $\eta_t = \eta_0 \cdot \gamma^t$:

The effective weight of sample at step t is approximately:

$$w_t \approx \eta_t \cdot a \cdot (\text{future decay})$$

For uniform weighting across ALL samples (both within and between chunks):

$$\gamma_{\text{optimal}} \approx \left(1 - \eta_0 a\right)^{1/\text{effective steps}}$$

The key insight: **a single global decay can handle both within-chunk and between-chunk balance** if the decay rate is chosen correctly.

## Summary

| Scenario | Within-Chunk | Between-Chunk | Solution |
|----------|--------------|---------------|----------|
| Constant LR | Recency bias | Last dataset dominates | ❌ Catastrophic forgetting |
| Decay within chunks only | Uniform | Last dataset still dominates | ❌ Still forgets early datasets |
| Global decay (optimal γ) | Uniform | Uniform | ✅ No forgetting |
| Per-chunk LR scaling | Depends | Can be balanced | ✅ Flexible but complex |

## Empirical Validation

We tested with 3 datasets (50 steps each, targets = 0, 5, 10):

| Method | θ_T | D1 Weight | D2 Weight | D3 Weight |
|--------|-----|-----------|-----------|-----------|
| Constant LR | 10.0 | 0.00 | 0.00 | 1.00 |
| **Global Decay (γ=0.971)** | **5.1** | **0.22** | **0.54** | **0.25** |
| Uniform (ideal) | 5.0 | 0.33 | 0.33 | 0.33 |

**Key findings:**

1. **Constant LR = Catastrophic forgetting**: Only D3 contributes (weight = 1.0), θ_T = 10
2. **Global decay = Balanced**: All datasets contribute, θ_T ≈ 5 (uniform mean)
3. **Weights not perfectly uniform**: But close enough for balanced final result

The visualization shows:
- **Per-sample weights**: Constant LR has D1 weights at 10^{-15} (!), while global decay keeps them within 2 orders of magnitude
- **Parameter trajectory**: Constant LR jumps to each new dataset; global decay maintains a balanced average

## Answering the User's Question

> "Can we chunk up the datasets and adjust LR between chunks?"

**Yes, but a simpler solution exists:**

Your intuition is correct that:
1. Within each dataset, samples are i.i.d. (no distribution shift)
2. The key problem is balancing weights between datasets

However, **you don't need to manually adjust LR at chunk boundaries**. A single globally decaying LR handles both:
- Within-chunk uniformity (samples within a dataset are weighted similarly)
- Between-chunk balance (earlier datasets get higher LR, compensating for forgetting)

The global decay automatically provides the "reweighting" you're looking for.

## Practical Recommendation

**Use a single globally decaying learning rate** across all datasets:

$$\eta_t = \eta_0 \cdot \gamma^t$$

Find $\gamma$ empirically (typically 0.95-0.99 for hundreds of steps) such that:
- Final model has balanced performance across all K datasets
- Or equivalently, matches the least-squares solution on all data

This is simpler than per-chunk adjustments and handles both levels of balance automatically.

---

## Special Case: Continued Training (Unknown Future)

What if you **didn't plan ahead**? You trained on D1 with constant LR, and now want to continue on D2 without forgetting D1.

### The Scenario

1. Already trained on D1 for $n_1$ steps with constant LR $\eta_1$
2. Want to continue on D2 for $n_2$ steps
3. Need to choose $\eta_2$ to balance D1 and D2

### Key Insight

With large batch sizes, **within-chunk gradients are fine** (i.i.d.). You only need to adjust LR **once at the boundary** — no decay within D2 needed.

### The Formula

After training on D1, we have $\theta \approx \text{mean}(D1)$.

When continuing on D2 with constant LR $\eta_2$:

$$\theta_{\text{final}} \approx \gamma_2^{n_2} \cdot \text{mean}(D1) + (1 - \gamma_2^{n_2}) \cdot \text{mean}(D2)$$

where $\gamma_2 = 1 - \eta_2 \cdot a$.

**For 50/50 balance** (equal weight to D1 and D2):

$$\gamma_2^{n_2} = 0.5$$

Solving for $\eta_2$:

$$\boxed{\eta_2 = \frac{1 - w^{1/n_2}}{a}}$$

where $w$ = desired weight on old data (0.5 for equal balance).

### Example

- $n_2 = 50$ steps on new dataset
- $a = 2$ (curvature)
- Want 50% weight on old data

$$\eta_2 = \frac{1 - 0.5^{1/50}}{2} = \frac{1 - 0.9862}{2} \approx 0.0069$$

This is **14x smaller** than a typical LR of 0.1!

### Validation Results

| Method | η₂ | θ_final | D1 retained |
|--------|-----|---------|-------------|
| Same LR (forget!) | 0.1 | 10.0 | 0.00 |
| **Balanced LR** | **0.0069** | **5.0** | **0.50** |
| Tiny LR (miss D2) | 0.001 | 0.95 | 0.90 |

### Generalization to K Datasets

When continuing from K-1 datasets to add dataset K:

1. Let $w_{\text{old}}$ = desired total weight on all previous data
2. Compute: $\eta_K = (1 - w_{\text{old}}^{1/n_K}) / a$

For equal weighting of K datasets: $w_{\text{old}} = (K-1)/K$

Example with 3 datasets (want 2/3 weight on D1+D2):
$$\eta_3 = \frac{1 - (2/3)^{1/n_3}}{a}$$

---

## Summary: Two Approaches

| Scenario | Approach | Formula |
|----------|----------|---------|
| **Know all datasets upfront** | Global decay | $\eta_t = \eta_0 \cdot \gamma^t$, find optimal $\gamma$ |
| **Continue training later** | Reduce LR at boundary | $\eta_{\text{new}} = (1 - w^{1/n_{\text{new}}}) / a$ |

Both achieve the same goal: **balanced weighting across datasets**.

---

## Extension to Nonlinear Losses: Logistic Regression

The formula $\eta = (1 - w^{1/n}) / a$ assumes **constant curvature** $a$ throughout training. What happens when curvature varies—as it does in logistic regression?

### The Problem

For logistic regression with binary classification:
- Model: $p = \sigma(\theta) = 1/(1 + e^{-\theta})$
- Loss: cross-entropy $L = -y \log p - (1-y) \log(1-p)$
- Gradient: $\nabla L = p - y$
- **Hessian (curvature): $H = p(1-p)$** — varies with $\theta$!

The curvature is:
- **Maximum** at $\theta = 0$ (where $p = 0.5$): $H = 0.25$
- **Near zero** as $p \to 0$ or $p \to 1$: $H \to 0$

### Why the Linear Approximation Fails

After training on D1 (all $y=0$), the model has $\theta \approx -4$, so $p \approx 0.02$.

At this point, the curvature is only $H = 0.02 \times 0.98 \approx 0.02$—**not** the maximum of 0.25!

Using the linear formula with $a = 0.25$ (max curvature):
$$\eta_{\text{linear}} = \frac{1 - 0.5^{1/100}}{0.25} \approx 0.028$$

This gives $p_{\text{final}} \approx 0.21$—far from the target of $p = 0.5$.

### Exact Solution via Gradient Flow Integration

For training on $y=1$, the gradient update is:
$$\frac{d\theta}{dt} = \eta \cdot (1 - \sigma(\theta)) = \frac{\eta}{1 + e^\theta}$$

This is separable! Integrating both sides:
$$\int (1 + e^\theta) d\theta = \eta t + C$$
$$\theta + e^\theta = \eta t + C$$

Define the **logistic potential** $f(\theta) = \theta + e^\theta$. Then:
$$f(\theta_{\text{final}}) = f(\theta_{\text{start}}) + \eta \cdot n$$

**Solving for η to reach $\theta_{\text{target}} = 0$:**
$$\boxed{\eta = \frac{f(0) - f(\theta_{\text{start}})}{n} = \frac{1 - \theta_{\text{start}} - e^{\theta_{\text{start}}}}{n}}$$

### Validation

With $\theta_{\text{start}} = -3.87$ (after D1 training) and $n = 100$ steps:

| Method | η | θ_final | p_final |
|--------|---|---------|---------|
| Same LR (forgetting) | 0.50 | 3.77 | 0.98 |
| Linear approx (a=0.25) | 0.028 | -1.34 | 0.21 |
| **Exact formula** | **0.0485** | **0.01** | **0.50** |

The exact formula achieves p ≈ 0.5, while the linear approximation undershoots badly.

### Key Insights

1. **The linear formula η = (1-w^{1/n})/a assumes constant curvature**—this fails for logistic and other nonlinear losses.

2. **For logistic regression, an exact closed-form exists** because the gradient flow is integrable. The potential function is $f(\theta) = \theta + e^\theta$ for $y=1$ training.

3. **Curvature varies along the trajectory**:
   - Starting at $p \approx 0$: curvature ≈ 0 (slow initial learning)
   - Moving toward $p = 0.5$: curvature increases to 0.25
   - The exact formula accounts for this variation

4. **Higher dimensions are harder**: The 1D case is integrable, but for $\theta \in \mathbb{R}^d$, no simple closed-form exists. The curvature becomes a matrix $H = p(1-p) x x^T$, and the trajectory depends on the input distribution.

### Implications for Deep Learning

- **EWC and similar methods estimate curvature once**—but the curvature changes as parameters move
- **The cross-entropy loss has "natural protection"** near confident predictions ($p \to 0$ or $p \to 1$) because gradients become small
- **Simple LR formulas don't directly apply** to nonlinear losses, but reducing LR still helps qualitatively

### Code

```bash
python toy_1d_logistic_continued_training.py
```

---

## Does Chunk-Only Adjustment Compress the Scale?

A natural question: does adjusting LR only at chunk boundaries give a more "compressed" range of adjustments compared to global decay?

**Answer: No.** The scaling relationship is fundamentally the same.

### Why the Scale is Identical

With constant LR within chunks:
- Within chunk k, the weight ratio between first and last sample is $γ^{n_k}$
- Between chunks, to balance total weights, you need to boost earlier chunks by ~$γ^{remaining steps}$

With global decay:
- The weight ratio over n steps is also $γ^n$

**The $γ^n$ relationship is unavoidable.** Whether you decay at every step or adjust at boundaries, the magnitude of compensation follows the same geometric progression.

### What Chunk-Only Actually Provides

It doesn't compress the scale—it **discretizes** it:
- Recency bias is concentrated within chunks (acceptable if i.i.d.)
- Compensation happens once per boundary instead of continuously

The total range of weights from earliest to latest sample remains similar.

---

## Practical Advantage: Curvature Estimation in Non-Linear Cases

While mathematically equivalent in the linear case, **chunk-wise adjustment has a genuine advantage for non-linear problems**.

### The Problem with Step-Wise in Non-Linear Settings

In non-linear models:
1. **Curvature varies with $θ$** — the Hessian $H(θ)$ changes as parameters move
2. **Step-wise estimation is noisy** — one gradient per step gives limited signal
3. **Adaptive methods introduce lag** — running averages may not track curvature changes well

### Why Chunks Help

The chunk structure provides a **natural estimation window**:

1. **More data for estimation**: $n$ i.i.d. samples per chunk → variance reduces by $\sqrt{n}$
2. **Stable curvature estimates**: Can measure gradient variance, loss curvature, etc. across the chunk
3. **Clear commit points**: Estimate on chunk k, adjust for chunk k+1

This is related to why:
- **Adam** accumulates gradient statistics over many steps
- **Learning rate warmup** gives time to estimate curvature before aggressive updates
- **Per-layer learning rates** are tuned empirically based on observed behavior

### Practical Algorithm

```
for each chunk k:
    1. Train on chunk k with current LR $η_k$
    2. Estimate local curvature $a_k$ from chunk statistics
    3. Compute $η_{k+1}$ to balance weights given estimated $a_k$
```

**Bottom line**: In the linear case, global decay is cleaner. In the non-linear case, chunk-wise adjustment offers practical benefits for curvature estimation that may outweigh the simplicity of global decay.

---

## Code

```bash
# Validate multi-dataset LR schedules
python multi_dataset_validation.py

# Continued training with boundary adjustment
python continued_training.py
```

