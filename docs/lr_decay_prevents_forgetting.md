# Preventing Catastrophic Forgetting with Learning Rate Decay

## Summary

We demonstrate that **exponentially decaying learning rates can counteract catastrophic forgetting in SGD**, achieving nearly uniform weighting of samples across time—equivalent to what you'd get from batch training on all data at once.

## The Problem: Exponential Forgetting in SGD

Standard SGD with constant learning rate exhibits **exponential forgetting**. For a 1D quadratic loss:

$$\ell_t(\theta) = \frac{a}{2}(\theta - b_t)^2$$

The SGD update is:

$$\theta_{t+1} = (1 - \eta a)\theta_t + \eta a \cdot b_t$$

Unrolling this gives:

$$\theta_T = (1-\eta a)^T \theta_0 + \eta a \sum_{t=0}^{T-1} (1-\eta a)^{T-1-t} b_t$$

The contribution of sample $b_t$ to $\theta_T$ is weighted by:

$$w_t \propto (1-\eta a)^{T-1-t}$$

This means **recent samples have exponentially more influence** than earlier samples. With decay factor $\gamma = 1 - \eta a = 0.8$ and $T=100$ steps, the first sample has weight $0.8^{99} \approx 10^{-10}$ relative to the last sample!

## The Solution: Decaying Learning Rate

To counteract forgetting, use a **time-varying learning rate**:

$$\eta_t = \eta_0 \cdot \gamma^t$$

where $\gamma < 1$ is the decay rate.

### Why It Works

With decaying LR:
- **Early samples** get large learning rates → large initial updates
- **Later samples** get smaller learning rates → smaller updates
- This **compensates** for the fact that early samples get "forgotten" through subsequent updates

The decay in learning rate counterbalances the decay from forgetting, resulting in approximately uniform influence across all samples.

### Finding the Optimal Decay Rate

The optimal $\gamma$ depends on the problem parameters. In our experiments:

| Setting | Optimal γ | Result |
|---------|-----------|--------|
| 1D toy (η=0.1, a=2, T=100) | 0.944 | θ_T ≈ 5.0 (uniform mean) |
| Polynomial (η=0.1, T=100) | 0.976 | MSE ratio ≈ 1.0x |

## Experimental Results

### 1D Toy Example

Target sequence: $b_t$ linearly interpolates from 0 to 10 over 100 steps.
Uniform mean: 5.0

| Method | θ_T | Bias |
|--------|-----|------|
| Constant LR | 9.18 | +20.5 steps toward recent |
| **Optimal Decay (γ=0.944)** | **4.90** | **≈0 (uniform!)** |

### Polynomial Feature Space

Linear model with Chebyshev polynomial features, target interpolates from sin(2πx) to cos(4πx)·0.5 + 0.3x.

| Method | MSE Target 1 | MSE Target 2 | Ratio |
|--------|-------------|-------------|-------|
| Constant LR | 0.55 | 0.02 | **25x** (catastrophic forgetting) |
| **Decaying LR (γ=0.976)** | **0.20** | **0.19** | **1.0x** |
| Least Squares (uniform) | 0.19 | 0.19 | 1.0x |

**Key finding**: Decaying LR achieves essentially the same balanced fit as the optimal least squares solution computed on all samples with uniform weighting!

## Visualization

The experiments show:

1. **Constant LR**: Model completely forgets Target 1, only fits Target 2 (recent data)
2. **Decaying LR**: Model maintains balanced fit to both targets
3. **MSE to Least Squares**: Decaying LR is 32x closer to the uniform solution than constant LR

## Implications for Continual Learning

This simple analysis suggests that **learning rate schedules can be designed to prevent forgetting**:

1. **No replay needed**: Unlike methods that store and replay old samples, LR decay works without additional memory
2. **No architecture changes**: Works with standard models, just modify the optimizer
3. **Principled approach**: The decay rate can be derived from the forgetting dynamics

### Limitations

- This analysis assumes:
  - Quadratic/convex local loss landscape
  - Known training horizon $T$
  - Stationary curvature (Hessian)
  
- In deep learning:
  - Loss landscape is non-convex
  - Curvature varies across parameters and time
  - The optimal decay rate may need to be adaptive

### Future Directions

1. **Adaptive decay**: Learn or estimate the optimal γ online
2. **Per-parameter decay**: Different decay rates for different parameter groups
3. **Connection to other methods**: How does this relate to EWC, synaptic intelligence, etc.?
4. **Deep networks**: Extend analysis to non-convex settings

## Code

The experiments can be reproduced with:

```bash
# 1D toy example with reweighting
python toy_1d_reweighted.py

# Polynomial feature space comparison
python polynomial_sgd_reweighted.py
```

## Mathematical Intuition

The key insight is that SGD can be viewed as computing a **time-weighted average**:

$$\theta_T \approx \sum_t w_t \cdot \text{(gradient contribution from sample } t\text{)}$$

With constant LR: $w_t \propto \gamma^{T-t}$ → exponential recency bias

With decaying LR $\eta_t = \eta_0 \gamma^t$: The decay in $\eta_t$ cancels the decay from forgetting, giving $w_t \approx \text{constant}$.

This is analogous to **importance sampling**: we're reweighting the gradient contributions to achieve a different (uniform) target distribution over samples.

## Conclusion

**Catastrophic forgetting in SGD is not inevitable**. By carefully choosing a decaying learning rate schedule, we can achieve uniform weighting over the training trajectory, preventing the model from forgetting early data. In our experiments, the optimal decaying LR achieves nearly identical results to batch least squares with uniform sample weights.

This provides a simple, memory-free approach to continual learning that could complement or replace more complex methods like experience replay or regularization-based approaches.

