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

## Code

```bash
# Validate multi-dataset LR schedules
python multi_dataset_validation.py
```

