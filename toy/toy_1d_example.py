"""
1D Toy Example: SGD Exponential Forgetting

Demonstrates how constant-step SGD on a quadratic loss exhibits
exponential forgetting of earlier samples.

Loss at time t: ℓ_t(θ) = (a/2)(θ - b_t)²
SGD update: θ_{t+1} = (1-ηa)θ_t + ηa·b_t

The contribution of b_t to θ_T is weighted by w_t ∝ (1-ηa)^{T-t}
"""

import numpy as np
import matplotlib.pyplot as plt


def run_sgd_1d(theta_0: float, b_sequence: np.ndarray, a: float, eta: float) -> np.ndarray:
    """
    Run 1D SGD on quadratic losses.

    Args:
        theta_0: Initial parameter value
        b_sequence: Array of targets b_t for each time step
        a: Curvature of the quadratic loss
        eta: Learning rate

    Returns:
        Array of theta values at each time step (including theta_0)
    """
    T = len(b_sequence)
    thetas = np.zeros(T + 1)
    thetas[0] = theta_0

    decay = 1 - eta * a

    for t in range(T):
        # θ_{t+1} = (1-ηa)θ_t + ηa·b_t
        thetas[t + 1] = decay * thetas[t] + eta * a * b_sequence[t]

    return thetas


def closed_form_theta_T(theta_0: float, b_sequence: np.ndarray, a: float, eta: float) -> float:
    """
    Compute θ_T using the closed-form solution:
    θ_T = (1-ηa)^T θ_0 + ηa Σ_{t=1}^T (1-ηa)^{T-t} b_t
    """
    T = len(b_sequence)
    decay = 1 - eta * a

    # Initial condition contribution
    init_contrib = (decay ** T) * theta_0

    # Sum over all time steps
    weighted_sum = 0.0
    for t in range(T):
        # t is 0-indexed, so weight is decay^(T-1-t) for the paper's 1-indexed version
        weight = decay ** (T - 1 - t)
        weighted_sum += weight * b_sequence[t]

    return init_contrib + eta * a * weighted_sum


def compute_influence_weights(T: int, a: float, eta: float) -> np.ndarray:
    """
    Compute the influence weight of each time step on θ_T.
    w_t ∝ (1-ηa)^{T-t}
    """
    decay = 1 - eta * a
    weights = np.array([decay ** (T - 1 - t) for t in range(T)])
    # Normalize to sum to 1 for visualization
    return weights / weights.sum()


def main():
    # Parameters
    a = 2.0       # Curvature
    eta = 0.1     # Learning rate
    T = 50        # Number of time steps
    theta_0 = 0.0 # Initial parameter

    # Ensure stability: η·a < 1 for decay factor in (0, 1)
    decay = 1 - eta * a
    print(f"Parameters: a={a}, η={eta}, T={T}")
    print(f"Decay factor (1-ηa) = {decay}")
    print(f"Stable? {0 < decay < 1}\n")

    # Create a non-stationary target sequence
    # Example: targets shift from 0 to 10 over time
    b_sequence = np.linspace(0, 10, T)

    # Run SGD
    thetas = run_sgd_1d(theta_0, b_sequence, a, eta)

    # Verify with closed-form solution
    theta_T_closed = closed_form_theta_T(theta_0, b_sequence, a, eta)
    print(f"θ_T from SGD simulation: {thetas[-1]:.6f}")
    print(f"θ_T from closed-form:    {theta_T_closed:.6f}")
    print(f"Difference: {abs(thetas[-1] - theta_T_closed):.2e}\n")

    # Compute influence weights
    weights = compute_influence_weights(T, a, eta)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Target sequence and parameter trajectory
    ax1 = axes[0, 0]
    ax1.plot(range(T), b_sequence, 'b-', label='Target $b_t$', linewidth=2)
    ax1.plot(range(T + 1), thetas, 'r-', label='Parameter $θ_t$', linewidth=2)
    ax1.set_xlabel('Time step $t$')
    ax1.set_ylabel('Value')
    ax1.set_title('SGD Tracking a Non-Stationary Target')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Influence weights (log scale)
    ax2 = axes[0, 1]
    ax2.semilogy(range(T), weights, 'g-', linewidth=2)
    ax2.set_xlabel('Time step $t$')
    ax2.set_ylabel('Influence weight $w_t$ (log scale)')
    ax2.set_title('Exponential Decay of Sample Influence')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Influence weights (linear scale) - shows recency bias clearly
    ax3 = axes[1, 0]
    ax3.bar(range(T), weights, color='green', alpha=0.7)
    ax3.set_xlabel('Time step $t$')
    ax3.set_ylabel('Influence weight $w_t$')
    ax3.set_title('Sample Influence Weights (Linear Scale)')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Compare different learning rates
    ax4 = axes[1, 1]
    etas = [0.05, 0.1, 0.2, 0.4]
    for eta_val in etas:
        if eta_val * a < 1:  # Only stable learning rates
            w = compute_influence_weights(T, a, eta_val)
            ax4.semilogy(range(T), w, label=f'η={eta_val}', linewidth=2)
    ax4.set_xlabel('Time step $t$')
    ax4.set_ylabel('Influence weight $w_t$ (log scale)')
    ax4.set_title('Effect of Learning Rate on Forgetting')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('toy_1d_results.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Additional analysis: effective memory length
    print("Effective Memory Analysis:")
    print("-" * 40)
    for eta_val in etas:
        if eta_val * a < 1:
            decay_val = 1 - eta_val * a
            # Half-life: number of steps for weight to decay by half
            half_life = -np.log(2) / np.log(decay_val) if decay_val > 0 else float('inf')
            print(f"η={eta_val}: decay={decay_val:.2f}, half-life={half_life:.1f} steps")


if __name__ == "__main__":
    main()

