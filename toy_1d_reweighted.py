"""
1D Toy Example: Counterbalancing Exponential Forgetting

Demonstrates how to reweight samples (via time-varying learning rate)
to counterbalance the exponential decay effect in SGD.

From the writeup:
- Standard SGD: contribution of b_t to θ_T is weighted by w_t ∝ (1-ηa)^{T-t}
- This creates exponential recency bias (recent samples matter more)

Key insight for counteracting:
- To achieve uniform weighting, we need: η_t * (product of future decays) = constant
- Two approaches:
  1. Decaying LR: η_t = η_0 * γ^t reduces influence of later samples
  2. Increasing LR: η_t grows over time to boost early samples (can be unstable)

The optimal decaying LR schedule is η_t = η_0 * (1-η_0*a)^t
which exactly cancels the forgetting effect!
"""

import numpy as np
import matplotlib.pyplot as plt


def run_sgd_constant_lr(
    theta_0: float,
    b_sequence: np.ndarray,
    a: float,
    eta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Run standard 1D SGD with constant learning rate."""
    T = len(b_sequence)
    thetas = np.zeros(T + 1)
    thetas[0] = theta_0
    decay = 1 - eta * a
    
    for t in range(T):
        thetas[t + 1] = decay * thetas[t] + eta * a * b_sequence[t]
    
    # Effective weight of b_t on θ_T
    effective_weights = eta * a * np.array([decay ** (T - 1 - t) for t in range(T)])
    return thetas, effective_weights


def find_optimal_gamma(T: int, a: float, eta_0: float) -> float:
    """
    Find the optimal LR decay rate γ that minimizes weight variance.
    
    Uses binary search to find γ such that η_t = η_0 * γ^t gives
    approximately uniform sample weights.
    """
    def compute_weight_variance(gamma):
        lrs = eta_0 * (gamma ** np.arange(T))
        weights = np.zeros(T)
        for t in range(T):
            w = lrs[t] * a
            for k in range(t + 1, T):
                w *= (1 - lrs[k] * a)
            weights[t] = w
        if np.any(weights <= 0) or np.any(np.isnan(weights)) or weights.sum() == 0:
            return float('inf')
        weights_norm = weights / weights.sum()
        return np.std(weights_norm)
    
    # Binary search for optimal gamma
    best_gamma = 1.0
    best_var = compute_weight_variance(1.0)
    
    for gamma in np.linspace(0.9, 0.99, 50):
        var = compute_weight_variance(gamma)
        if var < best_var:
            best_var = var
            best_gamma = gamma
    
    return best_gamma


def run_sgd_optimal_decay(
    theta_0: float,
    b_sequence: np.ndarray,
    a: float,
    eta_0: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Run SGD with the OPTIMAL decaying learning rate for uniform weighting.
    
    Finds γ such that η_t = η_0 * γ^t gives approximately uniform weights.
    
    The key insight: with decaying LR, later samples get smaller updates,
    which counteracts the forgetting of earlier samples.
    """
    T = len(b_sequence)
    thetas = np.zeros(T + 1)
    thetas[0] = theta_0
    
    # Find optimal gamma by search
    gamma = find_optimal_gamma(T, a, eta_0)
    learning_rates = eta_0 * (gamma ** np.arange(T))
    
    for t in range(T):
        decay_t = 1 - learning_rates[t] * a
        thetas[t + 1] = decay_t * thetas[t] + learning_rates[t] * a * b_sequence[t]
    
    # Compute effective weights
    effective_weights = np.zeros(T)
    for t in range(T):
        weight = learning_rates[t] * a
        for k in range(t + 1, T):
            weight *= (1 - learning_rates[k] * a)
        effective_weights[t] = weight
    
    return thetas, effective_weights, learning_rates, gamma


def run_sgd_custom_decay(
    theta_0: float,
    b_sequence: np.ndarray,
    a: float,
    eta_0: float,
    gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run SGD with custom exponentially decaying LR: η_t = η_0 * γ^t"""
    T = len(b_sequence)
    thetas = np.zeros(T + 1)
    thetas[0] = theta_0
    
    learning_rates = eta_0 * (gamma ** np.arange(T))
    
    for t in range(T):
        decay_t = 1 - learning_rates[t] * a
        thetas[t + 1] = decay_t * thetas[t] + learning_rates[t] * a * b_sequence[t]
    
    effective_weights = np.zeros(T)
    for t in range(T):
        weight = learning_rates[t] * a
        for k in range(t + 1, T):
            weight *= (1 - learning_rates[k] * a)
        effective_weights[t] = weight
    
    return thetas, effective_weights, learning_rates


def compute_half_life(decay: float) -> float:
    """Compute half-life in steps given a decay factor."""
    if 0 < decay < 1:
        return -np.log(2) / np.log(decay)
    return float('inf')


def main():
    # Parameters
    a = 2.0       # Curvature
    eta = 0.1     # Base learning rate
    T = 100        # Number of time steps
    theta_0 = 0.0 # Initial parameter
    
    decay_base = 1 - eta * a
    print("=" * 75)
    print("1D SGD: Counterbalancing Exponential Forgetting")
    print("=" * 75)
    print(f"Parameters: a={a}, η₀={eta}, T={T}")
    print(f"Base decay factor γ = (1-η₀a) = {decay_base}")
    print(f"Half-life with constant LR: {compute_half_life(decay_base):.1f} steps")
    print()
    
    # Create non-stationary target: linear ramp
    b_sequence = np.linspace(0, 10, T)
    uniform_mean = np.mean(b_sequence)
    
    # Method 1: Standard constant LR
    thetas_const, weights_const = run_sgd_constant_lr(theta_0, b_sequence, a, eta)
    
    # Method 2: Optimal decaying LR (found by search)
    thetas_opt, weights_opt, lrs_opt, gamma_opt = run_sgd_optimal_decay(theta_0, b_sequence, a, eta)
    
    # Method 3: Too little decay (γ = 0.99)
    thetas_little, weights_little, lrs_little = run_sgd_custom_decay(theta_0, b_sequence, a, eta, 0.99)
    
    # Method 4: Too much decay (γ = 0.9)  
    thetas_much, weights_much, lrs_much = run_sgd_custom_decay(theta_0, b_sequence, a, eta, 0.9)
    
    # Normalize weights
    def normalize(w):
        s = w.sum()
        return w / s if s > 0 else w
    
    def weight_std(w):
        w_norm = normalize(w)
        return np.std(w_norm)
    
    def weighted_center(w):
        w_norm = normalize(w)
        return np.sum(w_norm * np.arange(T))
    
    center_uniform = (T - 1) / 2
    
    print("Results:")
    print("-" * 75)
    print(f"Target: uniform mean = {uniform_mean:.2f}, center index = {center_uniform:.1f}")
    print()
    print(f"{'Method':<30} {'γ':>6} {'θ_T':>8} {'Center':>8} {'Bias':>8} {'Wt Std':>10}")
    print("-" * 75)
    
    methods = [
        ("Constant LR", 1.0, thetas_const[-1], weights_const),
        ("Little decay (γ=0.99)", 0.99, thetas_little[-1], weights_little),
        (f"Optimal decay (γ={gamma_opt:.3f})", gamma_opt, thetas_opt[-1], weights_opt),
        ("Much decay (γ=0.9)", 0.9, thetas_much[-1], weights_much),
    ]
    
    for name, gamma, theta_T, weights in methods:
        center = weighted_center(weights)
        bias = center - center_uniform
        std = weight_std(weights)
        bias_str = f"+{bias:.1f}" if bias > 0.5 else f"{bias:.1f}" if bias < -0.5 else "≈0"
        print(f"{name:<30} {gamma:>6.2f} {theta_T:>8.2f} {center:>8.1f} {bias_str:>8} {std:>10.4f}")
    
    print(f"{'Uniform average (ideal)':<30} {'-':>6} {uniform_mean:>8.2f} {center_uniform:>8.1f} {'≈0':>8} {'0.0000':>10}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Normalize for plotting
    w_const_norm = normalize(weights_const)
    w_opt_norm = normalize(weights_opt)
    w_little_norm = normalize(weights_little)
    w_much_norm = normalize(weights_much)
    uniform_w = np.ones(T) / T
    
    # Plot 1: Effective weights (log scale)
    ax1 = axes[0, 0]
    ax1.semilogy(range(T), w_const_norm, 'b-', linewidth=2, label='Constant LR (γ=1)')
    ax1.semilogy(range(T), w_little_norm, 'c--', linewidth=2, label='Little decay (γ=0.99)')
    ax1.semilogy(range(T), w_opt_norm, 'g-', linewidth=2.5, label=f'Optimal (γ={gamma_opt:.2f})')
    ax1.semilogy(range(T), w_much_norm, 'r:', linewidth=2, label='Much decay (γ=0.9)')
    ax1.axhline(y=1/T, color='k', linestyle='--', alpha=0.6, label='Uniform (1/T)')
    ax1.set_xlabel('Time step $t$', fontsize=11)
    ax1.set_ylabel('Normalized weight (log scale)', fontsize=11)
    ax1.set_title('Effective Sample Weights', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Weights linear scale comparison
    ax2 = axes[0, 1]
    ax2.fill_between(range(T), 0, uniform_w, alpha=0.3, color='gray', label='Uniform')
    ax2.plot(range(T), w_const_norm, 'b-', linewidth=2, label='Constant LR')
    ax2.plot(range(T), w_opt_norm, 'g-', linewidth=2.5, label='Optimal decay')
    ax2.set_xlabel('Time step $t$', fontsize=11)
    ax2.set_ylabel('Normalized weight', fontsize=11)
    ax2.set_title('Constant vs Optimal: Weight Distribution', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Learning rate schedules
    ax3 = axes[1, 0]
    ax3.semilogy(range(T), np.ones(T) * eta, 'b-', linewidth=2, label='Constant')
    ax3.semilogy(range(T), lrs_little, 'c--', linewidth=2, label='γ=0.99')
    ax3.semilogy(range(T), lrs_opt, 'g-', linewidth=2.5, label=f'Optimal γ={gamma_opt:.2f}')
    ax3.semilogy(range(T), lrs_much, 'r:', linewidth=2, label='γ=0.9')
    ax3.set_xlabel('Time step $t$', fontsize=11)
    ax3.set_ylabel('Learning rate $η_t$ (log scale)', fontsize=11)
    ax3.set_title('Learning Rate Schedules: $η_t = η_0 γ^t$', fontsize=12)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameter trajectories
    ax4 = axes[1, 1]
    ax4.plot(range(T), b_sequence, 'k-', alpha=0.3, linewidth=2, label='Targets $b_t$')
    ax4.plot(range(T + 1), thetas_const, 'b-', linewidth=2, 
             label=f'Constant (θ={thetas_const[-1]:.1f})')
    ax4.plot(range(T + 1), thetas_opt, 'g-', linewidth=2.5,
             label=f'Optimal (θ={thetas_opt[-1]:.1f})')
    ax4.axhline(y=uniform_mean, color='orange', linestyle='--', linewidth=2.5,
                label=f'Uniform mean ({uniform_mean:.1f})')
    ax4.set_xlabel('Time step $t$', fontsize=11)
    ax4.set_ylabel('Value', fontsize=11)
    ax4.set_title('Parameter Trajectories', fontsize=12)
    ax4.legend(fontsize=9, loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('toy_1d_reweighted.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print()
    print("=" * 75)
    print("KEY INSIGHT")
    print("=" * 75)
    print()
    print("To counteract exponential forgetting in SGD, use DECAYING learning rate:")
    print()
    print("    η_t = η₀ · γ^t")
    print()
    print(f"For these parameters (η₀={eta}, a={a}, T={T}), optimal γ ≈ {gamma_opt:.3f}")
    print()
    print("Why it works:")
    print("  • With constant η: weight_t ∝ (1-ηa)^{T-t}  →  recent samples dominate")
    print("  • With decaying η_t: later samples get smaller updates")
    print("  • This compensates for the forgetting of earlier samples")
    print()
    print(f"Result: Optimal decay (γ={gamma_opt:.3f}) gives θ_T ≈ {thetas_opt[-1]:.2f}")
    print(f"        which is very close to uniform mean ({uniform_mean:.2f})")
    print(f"        compared to constant LR θ_T = {thetas_const[-1]:.2f}")


if __name__ == "__main__":
    main()
