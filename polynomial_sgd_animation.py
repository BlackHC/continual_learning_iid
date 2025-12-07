"""
Polynomial Feature Space SGD with Non-Stationary Targets

Linear model in polynomial feature space: f(x) = θ^T φ(x)
where φ(x) = [1, x, x², ..., x^d]

The target function interpolates between two functions over time,
demonstrating how SGD tracks a moving target with exponential forgetting.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def polynomial_features(x: np.ndarray, degree: int) -> np.ndarray:
    """
    Compute polynomial features φ(x) = [1, x, x², ..., x^d]
    
    Args:
        x: Input array of shape (n,)
        degree: Polynomial degree d
    
    Returns:
        Feature matrix of shape (n, d+1)
    """
    return np.column_stack([x**i for i in range(degree + 1)])


def target_function_1(x: np.ndarray) -> np.ndarray:
    """First target function: a sine wave"""
    return np.sin(2 * np.pi * x)


def target_function_2(x: np.ndarray) -> np.ndarray:
    """Second target function: a different pattern"""
    return np.cos(4 * np.pi * x) * 0.5 + 0.3 * x


def interpolated_target(x: np.ndarray, alpha: float) -> np.ndarray:
    """
    Interpolate between the two target functions.
    alpha=0 → function 1, alpha=1 → function 2
    """
    return (1 - alpha) * target_function_1(x) + alpha * target_function_2(x)


def sample_minibatch(
    x_range: tuple[float, float],
    batch_size: int,
    alpha: float,
    noise_std: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample a minibatch from the interpolated target function.
    
    Args:
        x_range: (min_x, max_x) range to sample from
        batch_size: Number of samples
        alpha: Interpolation parameter (0 to 1)
        noise_std: Standard deviation of observation noise
    
    Returns:
        (x, y) tuple of input and target arrays
    """
    x = np.random.uniform(x_range[0], x_range[1], batch_size)
    y = interpolated_target(x, alpha) + np.random.randn(batch_size) * noise_std
    return x, y


def sgd_step(
    theta: np.ndarray,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    degree: int,
    eta: float,
    use_chebyshev: bool = True
) -> np.ndarray:
    """
    Perform one SGD step for linear regression in feature space.
    
    Loss: L(θ) = (1/2n) Σ (y_i - θ^T φ(x_i))²
    Gradient: ∇L = -(1/n) Σ (y_i - θ^T φ(x_i)) φ(x_i)
    """
    if use_chebyshev:
        Phi = chebyshev_features(x_batch, degree)
    else:
        Phi = polynomial_features(x_batch, degree)
    
    predictions = Phi @ theta  # (batch_size,)
    residuals = y_batch - predictions  # (batch_size,)
    
    # Gradient: negative because we're minimizing
    gradient = -Phi.T @ residuals / len(x_batch)  # (degree+1,)
    
    # SGD update
    theta_new = theta - eta * gradient
    return theta_new


def run_sgd_training(
    degree: int,
    n_steps: int,
    batch_size: int,
    eta: float,
    x_range: tuple[float, float],
    noise_std: float = 0.1,
    use_chebyshev: bool = True
) -> tuple[list[np.ndarray], list[float]]:
    """
    Run SGD training with interpolating target.
    
    Returns:
        List of theta values at each step, and list of alpha values
    """
    # Initialize parameters near zero
    theta = np.zeros(degree + 1)
    
    thetas = [theta.copy()]
    alphas = []
    
    for step in range(n_steps):
        # Interpolation parameter: goes from 0 to 1 over training
        alpha = step / (n_steps - 1) if n_steps > 1 else 0
        alphas.append(alpha)
        
        # Sample minibatch from current interpolated target
        x_batch, y_batch = sample_minibatch(x_range, batch_size, alpha, noise_std)
        
        # SGD update
        theta = sgd_step(theta, x_batch, y_batch, degree, eta, use_chebyshev=use_chebyshev)
        thetas.append(theta.copy())
    
    return thetas, alphas


def create_animation(
    thetas: list[np.ndarray],
    alphas: list[float],
    degree: int,
    x_range: tuple[float, float],
    output_file: str = "polynomial_sgd_animation.gif",
    fps: int = 10,
    use_chebyshev: bool = True
):
    """Create an animation showing the model tracking the interpolating target."""
    
    # Dense x grid for plotting
    x_plot = np.linspace(x_range[0], x_range[1], 200)
    if use_chebyshev:
        Phi_plot = chebyshev_features(x_plot, degree)
    else:
        Phi_plot = polynomial_features(x_plot, degree)
    
    # Compute all predictions and targets
    y_func1 = target_function_1(x_plot)
    y_func2 = target_function_2(x_plot)
    
    # Set up the figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left plot: Functions
    ax1 = axes[0]
    ax1.set_xlim(x_range[0] - 0.1, x_range[1] + 0.1)
    ax1.set_ylim(-1.8, 1.8)
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('y', fontsize=12)
    ax1.set_title('SGD Tracking Non-Stationary Target', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Static lines for the two base functions
    ax1.plot(x_plot, y_func1, 'b--', alpha=0.4, linewidth=1.5, label='Target 1: sin(2πx)')
    ax1.plot(x_plot, y_func2, 'r--', alpha=0.4, linewidth=1.5, label='Target 2: cos(4πx)·0.5 + 0.3x')
    
    # Dynamic lines
    line_interp, = ax1.plot([], [], 'g-', linewidth=2.5, label='Current target (interpolated)')
    line_pred, = ax1.plot([], [], 'm-', linewidth=2.5, label='Model prediction')
    
    ax1.legend(loc='upper right', fontsize=9)
    
    # Right plot: Parameter evolution
    ax2 = axes[1]
    ax2.set_xlabel('Training step', fontsize=12)
    ax2.set_ylabel('Parameter value', fontsize=12)
    ax2.set_title('Parameter Trajectory', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # Convert thetas to array for plotting
    theta_array = np.array(thetas)
    n_params = theta_array.shape[1]
    
    ax2.set_xlim(0, len(thetas))
    y_max = np.abs(theta_array).max() * 1.2
    ax2.set_ylim(-y_max, y_max)
    
    # Lines for each parameter
    param_lines = []
    colors = plt.cm.viridis(np.linspace(0, 1, n_params))
    for i in range(n_params):
        line, = ax2.plot([], [], '-', color=colors[i], linewidth=1.5, label=f'θ_{i} (x^{i})')
        param_lines.append(line)
    ax2.legend(loc='upper left', fontsize=9, ncol=2)
    
    # Text annotation for step and alpha
    text_step = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, 
                         fontsize=11, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    def init():
        line_interp.set_data([], [])
        line_pred.set_data([], [])
        for line in param_lines:
            line.set_data([], [])
        text_step.set_text('')
        return [line_interp, line_pred, text_step] + param_lines
    
    def animate(frame):
        # Current alpha (use the alpha from the previous step for the current theta)
        alpha = alphas[frame] if frame < len(alphas) else alphas[-1]
        
        # Current interpolated target
        y_interp = interpolated_target(x_plot, alpha)
        line_interp.set_data(x_plot, y_interp)
        
        # Current model prediction
        theta = thetas[frame]
        y_pred = Phi_plot @ theta
        line_pred.set_data(x_plot, y_pred)
        
        # Update parameter trajectories
        for i, line in enumerate(param_lines):
            line.set_data(range(frame + 1), theta_array[:frame + 1, i])
        
        # Update text
        # text_step.set_text(f'Step: {frame}\n({alpha:2.0%})')
        text_step.set_text(f'Step: {frame}')
        
        return [line_interp, line_pred, text_step] + param_lines
    
    # Create animation
    n_frames = len(thetas)
    anim = FuncAnimation(fig, animate, init_func=init, frames=n_frames,
                         interval=1000//fps, blit=True)
    
    # Save as GIF
    print(f"Saving animation to {output_file}...")
    writer = PillowWriter(fps=fps)
    anim.save(output_file, writer=writer)
    print("Done!")
    
    plt.close(fig)
    return anim


def create_summary_figure(
    thetas: list[np.ndarray],
    alphas: list[float],
    degree: int,
    x_range: tuple[float, float],
    output_file: str = "polynomial_sgd_summary.png",
    use_chebyshev: bool = True
):
    """Create a static summary figure with multiple snapshots."""
    
    x_plot = np.linspace(x_range[0], x_range[1], 200)
    if use_chebyshev:
        Phi_plot = chebyshev_features(x_plot, degree)
    else:
        Phi_plot = polynomial_features(x_plot, degree)
    
    y_func1 = target_function_1(x_plot)
    y_func2 = target_function_2(x_plot)
    
    # Select frames to show
    n_steps = len(alphas)
    frame_indices = [0, n_steps // 4, n_steps // 2, 3 * n_steps // 4, n_steps - 1]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, frame in enumerate(frame_indices):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        
        alpha = alphas[frame]
        theta = thetas[frame + 1]  # +1 because thetas includes initial
        
        y_interp = interpolated_target(x_plot, alpha)
        y_pred = Phi_plot @ theta
        
        ax.plot(x_plot, y_func1, 'b--', alpha=0.3, linewidth=1, label='Target 1')
        ax.plot(x_plot, y_func2, 'r--', alpha=0.3, linewidth=1, label='Target 2')
        ax.plot(x_plot, y_interp, 'g-', linewidth=2, label='Current target')
        ax.plot(x_plot, y_pred, 'm-', linewidth=2, label='Model')
        
        ax.set_xlim(x_range[0] - 0.1, x_range[1] + 0.1)
        ax.set_ylim(-1.8, 1.8)
        # ax.set_title(f'Step {frame} ({alpha:2.0%})', fontsize=12)
        ax.set_title(f'Step {frame}', fontsize=12)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    
    # Last subplot: Parameter evolution
    ax = axes[1, 2]
    theta_array = np.array(thetas)
    n_params = theta_array.shape[1]
    colors = plt.cm.viridis(np.linspace(0, 1, n_params))
    
    for i in range(n_params):
        ax.plot(theta_array[:, i], '-', color=colors[i], linewidth=1.5, label=f'θ_{i}')
    
    ax.set_xlabel('Training step')
    ax.set_ylabel('Parameter value')
    ax.set_title('Parameter Trajectory')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary figure saved to {output_file}")


def chebyshev_features(x: np.ndarray, degree: int) -> np.ndarray:
    """
    Compute Chebyshev polynomial features (better conditioned than monomials).
    Maps x from [0,1] to [-1,1] and uses Chebyshev polynomials T_n.
    
    Args:
        x: Input array of shape (n,) in [0, 1]
        degree: Polynomial degree d
    
    Returns:
        Feature matrix of shape (n, d+1)
    """
    # Map [0,1] to [-1,1]
    x_mapped = 2 * x - 1
    
    features = np.zeros((len(x), degree + 1))
    if degree >= 0:
        features[:, 0] = 1  # T_0 = 1
    if degree >= 1:
        features[:, 1] = x_mapped  # T_1 = x
    
    # T_n(x) = 2x*T_{n-1}(x) - T_{n-2}(x)
    for n in range(2, degree + 1):
        features[:, n] = 2 * x_mapped * features[:, n-1] - features[:, n-2]
    
    return features


def sgd_step_chebyshev(
    theta: np.ndarray,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    degree: int,
    eta: float
) -> np.ndarray:
    """SGD step using Chebyshev features."""
    Phi = chebyshev_features(x_batch, degree)
    predictions = Phi @ theta
    residuals = y_batch - predictions
    gradient = -Phi.T @ residuals / len(x_batch)
    return theta - eta * gradient


def run_stationary_sgd(
    target_fn,
    degree: int,
    n_steps: int,
    batch_size: int,
    eta: float,
    x_range: tuple[float, float],
    noise_std: float = 0.1
) -> np.ndarray:
    """
    Run SGD training on a fixed (stationary) target function.
    Uses Chebyshev features for better conditioning.
    
    Returns:
        Final theta after training
    """
    theta = np.zeros(degree + 1)
    
    for _ in range(n_steps):
        # Sample minibatch from the fixed target
        x_batch = np.random.uniform(x_range[0], x_range[1], batch_size)
        y_batch = target_fn(x_batch) + np.random.randn(batch_size) * noise_std
        
        # SGD update with Chebyshev features
        theta = sgd_step_chebyshev(theta, x_batch, y_batch, degree, eta)
    
    return theta


def least_squares_solution(target_fn, degree: int, n_samples: int, x_range: tuple[float, float]) -> np.ndarray:
    """Compute the optimal least squares solution for comparison."""
    x = np.linspace(x_range[0], x_range[1], n_samples)
    y = target_fn(x)
    Phi = chebyshev_features(x, degree)
    # Solve normal equations: (Phi^T Phi) theta = Phi^T y
    theta = np.linalg.lstsq(Phi, y, rcond=None)[0]
    return theta


def test_stationary_fitting():
    """
    Test that the model can fit each target function well when trained stationarily.
    This verifies the model has enough capacity and training works correctly.
    """
    print("=" * 60)
    print("TEST: Stationary Fitting Verification")
    print("=" * 60)
    
    # Test parameters - using Chebyshev features for better conditioning
    degree = 12         # Higher degree for better approximation of trig functions
    n_steps = 2000      # More steps for convergence
    batch_size = 64     # Larger batches for stability
    eta = 0.5           # Conservative learning rate
    x_range = (0, 1)
    noise_std = 0.02    # Low noise for cleaner test
    
    np.random.seed(42)
    
    x_test = np.linspace(x_range[0], x_range[1], 200)
    Phi_test = chebyshev_features(x_test, degree)
    
    results = []
    
    for name, target_fn in [("Target 1 (sin)", target_function_1), 
                             ("Target 2 (cos)", target_function_2)]:
        print(f"\n{name}:")
        
        # First, compute optimal least squares solution
        theta_optimal = least_squares_solution(target_fn, degree, 500, x_range)
        y_pred_optimal = Phi_test @ theta_optimal
        y_true = target_fn(x_test)
        mse_optimal = np.mean((y_pred_optimal - y_true)**2)
        print(f"  Optimal (least squares) MSE: {mse_optimal:.6f}")
        
        # Now train with SGD
        theta_sgd = run_stationary_sgd(
            target_fn=target_fn,
            degree=degree,
            n_steps=n_steps,
            batch_size=batch_size,
            eta=eta,
            x_range=x_range,
            noise_std=noise_std
        )
        
        # Evaluate SGD
        y_pred_sgd = Phi_test @ theta_sgd
        mse_sgd = np.mean((y_pred_sgd - y_true)**2)
        max_error = np.max(np.abs(y_pred_sgd - y_true))
        
        print(f"  SGD MSE: {mse_sgd:.6f}")
        print(f"  SGD Max error: {max_error:.4f}")
        
        results.append((name, theta_sgd, theta_optimal, mse_sgd, mse_optimal, max_error))
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for idx, (name, theta_sgd, theta_optimal, mse_sgd, mse_optimal, max_error) in enumerate(results):
        ax = axes[idx]
        target_fn = target_function_1 if idx == 0 else target_function_2
        
        y_true = target_fn(x_test)
        y_pred_sgd = Phi_test @ theta_sgd
        y_pred_optimal = Phi_test @ theta_optimal
        
        ax.plot(x_test, y_true, 'g-', linewidth=2.5, label='True target')
        ax.plot(x_test, y_pred_optimal, 'b--', linewidth=2, label=f'Optimal (MSE={mse_optimal:.4f})')
        ax.plot(x_test, y_pred_sgd, 'm:', linewidth=2, label=f'SGD (MSE={mse_sgd:.4f})')
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(f'{name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('polynomial_sgd_stationary_fit_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nVisualization saved to polynomial_sgd_stationary_fit_test.png")
    
    # Check if fits are good enough
    print("\n" + "-" * 60)
    threshold = 0.01
    all_passed = True
    for name, theta_sgd, theta_optimal, mse_sgd, mse_optimal, max_error in results:
        passed = mse_sgd < threshold
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name} - SGD MSE {mse_sgd:.6f} {'<' if passed else '>='} {threshold}")
        all_passed = all_passed and passed
    
    print("-" * 60)
    if all_passed:
        print("All tests PASSED! Model can fit both targets well with SGD.")
    else:
        print("Some tests FAILED. May need more training or tuning.")
    
    return all_passed


def main():
    # First run the stationary fitting test
    test_stationary_fitting()
    print("\n")
    
    # Hyperparameters for non-stationary experiment
    degree = 12         # Match test degree
    n_steps = 100       # Training steps
    batch_size = 8     # Larger batches
    eta = 0.1           # Learning rate
    x_range = (0, 1)    # Input range
    noise_std = 0.02    # Low noise
    use_chebyshev = True
    
    print("=" * 50)
    print("Polynomial Feature Space SGD (Non-Stationary)")
    print("=" * 50)
    print(f"Feature type: {'Chebyshev' if use_chebyshev else 'Monomial'}")
    print(f"Polynomial degree: {degree} (→ {degree + 1} parameters)")
    print(f"Training steps: {n_steps}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {eta}")
    print(f"Noise std: {noise_std}")
    print()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run training
    print("Running SGD training with interpolating target...")
    thetas, alphas = run_sgd_training(
        degree=degree,
        n_steps=n_steps,
        batch_size=batch_size,
        eta=eta,
        x_range=x_range,
        noise_std=noise_std,
        use_chebyshev=use_chebyshev
    )
    
    # Create summary figure (static)
    create_summary_figure(thetas, alphas, degree, x_range, use_chebyshev=use_chebyshev)
    
    # Create animation
    create_animation(
        thetas, alphas, degree, x_range,
        output_file="polynomial_sgd_animation.gif",
        fps=10,
        use_chebyshev=use_chebyshev
    )
    
    # Print final analysis
    print()
    print("Analysis:")
    print("-" * 40)
    
    # Compare final model to both targets
    x_test = np.linspace(x_range[0], x_range[1], 100)
    if use_chebyshev:
        Phi_test = chebyshev_features(x_test, degree)
    else:
        Phi_test = polynomial_features(x_test, degree)
    
    theta_final = thetas[-1]
    y_pred_final = Phi_test @ theta_final
    
    mse_target1 = np.mean((y_pred_final - target_function_1(x_test))**2)
    mse_target2 = np.mean((y_pred_final - target_function_2(x_test))**2)
    
    print(f"Final model MSE to Target 1: {mse_target1:.4f}")
    print(f"Final model MSE to Target 2: {mse_target2:.4f}")
    print(f"Ratio (MSE1/MSE2): {mse_target1/mse_target2:.2f}x")
    print(f"\nThe model fits Target 2 better due to exponential forgetting!")


if __name__ == "__main__":
    main()

