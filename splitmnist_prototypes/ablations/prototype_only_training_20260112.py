"""
Prototype-Only Training Ablation

This experiment tests how well models can learn from prototype-generated samples alone,
without any real training data. We vary:
- K: Number of principal components (0 = mean only, up to 50)
- N: Number of samples per class (10 to 500)

And compare against training on N real samples per class.

Key question: Is the eigenspace a good compression of class information for training?
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)

from tqdm import tqdm

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the prototype-only training ablation."""
    # Ablation grid
    component_counts: list = field(default_factory=lambda: [0, 1, 2, 5, 10, 20, 50])
    sample_counts: list = field(default_factory=lambda: [10, 20, 50, 100, 200, 500])
    
    # Training
    batch_size: int = 128
    lr: float = 0.001  # Adam default
    target_steps: int = 500  # Target number of training steps
    num_seeds: int = 3
    
    # Model
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = False
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None


# =============================================================================
# Device Management
# =============================================================================

def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# =============================================================================
# Model
# =============================================================================

class SimpleMLP(nn.Module):
    """Simple MLP for MNIST classification."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        return self.net(x)


# =============================================================================
# Data utilities
# =============================================================================

def get_mnist(train=True):
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def get_class_samples(dataset, target_class):
    """Extract all samples of a specific class from a dataset."""
    samples = []
    for x, y in dataset:
        if y == target_class:
            samples.append(x.view(-1).numpy())  # Flatten to 784
    return np.array(samples)


# =============================================================================
# Class Prototype Storage
# =============================================================================

@dataclass
class ClassPrototype:
    """Stores eigenspace representation of a class for sample generation."""
    class_id: int
    mean: np.ndarray  # (784,) - class mean
    components: np.ndarray  # (n_components, 784) - scaled eigenvectors
    eigenvalues: np.ndarray  # (n_components,) - original eigenvalues
    residual_variance: float  # Unexplained variance for noise
    n_samples: int  # Number of training samples used


class PrototypeStore:
    """Manages class prototypes for all seen classes."""
    
    def __init__(self, n_components: int = 10):
        self.n_components = n_components
        self.prototypes: dict[int, ClassPrototype] = {}
        self.total_samples: int = 0
    
    def compute_and_store(self, class_id: int, samples: np.ndarray):
        """
        Compute eigenspace for a class and store prototype.
        
        Args:
            class_id: The class label
            samples: (N, 784) array of flattened samples
        """
        n_samples = len(samples)
        self.total_samples += n_samples
        
        # Compute mean
        mean = samples.mean(axis=0)
        centered = samples - mean
        
        # Compute covariance and eigendecomposition
        # Use SVD for numerical stability: X = U S V^T
        # Covariance = X^T X / (n-1) = V S^2 V^T / (n-1)
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        
        # Eigenvalues from singular values
        eigenvalues = (S ** 2) / (n_samples - 1)
        
        # Take top K components (use max available for storage, will subset during generation)
        k = min(self.n_components, len(eigenvalues))
        top_eigenvalues = eigenvalues[:k]
        top_eigenvectors = Vt[:k, :]  # Shape: (k, 784)
        
        # Store components = sqrt(eigenvalue) * eigenvector
        scaled_components = top_eigenvectors * np.sqrt(top_eigenvalues)[:, np.newaxis]
        
        # Residual variance: sum of remaining eigenvalues
        residual_variance = eigenvalues[k:].sum() if k < len(eigenvalues) else 0.0
        
        self.prototypes[class_id] = ClassPrototype(
            class_id=class_id,
            mean=mean,
            components=scaled_components,
            eigenvalues=top_eigenvalues,
            residual_variance=residual_variance,
            n_samples=n_samples,
        )
    
    def generate_samples(self, class_id: int, n_samples: int, 
                         n_components_to_use: Optional[int] = None,
                         add_residual_noise: bool = True) -> np.ndarray:
        """
        Generate samples for a class using stored prototype.
        
        Args:
            class_id: The class to generate samples for
            n_samples: Number of samples to generate
            n_components_to_use: Number of components to use (None = all stored)
            add_residual_noise: Whether to add isotropic noise for residual variance
            
        Returns:
            (n_samples, 784) array of generated samples
        """
        proto = self.prototypes[class_id]
        
        # Determine how many components to use
        if n_components_to_use is None:
            k = len(proto.eigenvalues)
        else:
            k = min(n_components_to_use, len(proto.eigenvalues))
        
        if k == 0:
            # Mean only - just return the mean repeated
            samples = np.tile(proto.mean, (n_samples, 1))
        else:
            # Sample coefficients from N(0, I) for the first k components
            z = np.random.randn(n_samples, k)
            
            # Generate: x = mean + z @ components[:k]
            samples = proto.mean + z @ proto.components[:k]
        
        # Add residual noise (isotropic)
        if add_residual_noise and proto.residual_variance > 0:
            # Spread residual variance across all dimensions
            noise_std = np.sqrt(proto.residual_variance / 784)
            samples += noise_std * np.random.randn(n_samples, 784)
        
        return samples


# =============================================================================
# Training Functions
# =============================================================================

def train_model(model, train_loader, optimizer, device, epochs: int):
    """Train model for specified number of epochs."""
    model.train()
    
    for epoch in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            output = model(x)
            loss = F.cross_entropy(output, y)
            loss.backward()
            optimizer.step()


def evaluate_model(model, test_loader, device) -> float:
    """Evaluate model accuracy on test set."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            pred = output.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    
    return correct / total


def compute_epochs(n_samples_per_class: int, batch_size: int, target_steps: int) -> int:
    """Compute number of epochs to achieve target training steps."""
    total_samples = n_samples_per_class * 10  # 10 classes
    steps_per_epoch = max(1, total_samples // batch_size)
    epochs = max(1, target_steps // steps_per_epoch)
    return epochs


# =============================================================================
# Main Training Functions
# =============================================================================

def train_on_prototype_samples(
    prototype_store: PrototypeStore,
    n_samples_per_class: int,
    n_components: int,
    device: torch.device,
    config: ExperimentConfig,
) -> float:
    """
    Train a model from scratch using only prototype-generated samples.
    
    Returns: Test accuracy on real MNIST test set
    """
    # Generate training data
    all_samples = []
    all_labels = []
    
    for class_id in range(10):
        samples = prototype_store.generate_samples(
            class_id, n_samples_per_class, 
            n_components_to_use=n_components,
            add_residual_noise=True
        )
        all_samples.append(samples)
        all_labels.extend([class_id] * n_samples_per_class)
    
    all_samples = np.vstack(all_samples)
    all_labels = np.array(all_labels)
    
    # Create dataset
    X = torch.tensor(all_samples, dtype=torch.float32)
    y = torch.tensor(all_labels, dtype=torch.long)
    train_dataset = TensorDataset(X, y)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    
    # Create model and optimizer
    model = SimpleMLP(hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    
    # Compute epochs
    epochs = compute_epochs(n_samples_per_class, config.batch_size, config.target_steps)
    
    # Train
    train_model(model, train_loader, optimizer, device, epochs)
    
    # Evaluate on real test set
    test_data = get_mnist(train=False)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)
    
    return evaluate_model(model, test_loader, device)


def train_on_real_samples(
    train_data,
    n_samples_per_class: int,
    device: torch.device,
    config: ExperimentConfig,
) -> float:
    """
    Train a model from scratch using N real samples per class.
    
    Returns: Test accuracy on real MNIST test set
    """
    # Collect samples for each class
    all_samples = []
    all_labels = []
    
    # Group by class
    class_samples = {i: [] for i in range(10)}
    for x, y in train_data:
        class_samples[y].append(x.view(-1).numpy())
    
    # Sample N from each class
    for class_id in range(10):
        samples = np.array(class_samples[class_id])
        n_available = len(samples)
        n_to_use = min(n_samples_per_class, n_available)
        
        indices = np.random.choice(n_available, n_to_use, replace=False)
        selected = samples[indices]
        
        all_samples.append(selected)
        all_labels.extend([class_id] * n_to_use)
    
    all_samples = np.vstack(all_samples)
    all_labels = np.array(all_labels)
    
    # Create dataset
    X = torch.tensor(all_samples, dtype=torch.float32)
    y = torch.tensor(all_labels, dtype=torch.long)
    train_dataset = TensorDataset(X, y)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    
    # Create model and optimizer
    model = SimpleMLP(hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    
    # Compute epochs
    epochs = compute_epochs(n_samples_per_class, config.batch_size, config.target_steps)
    
    # Train
    train_model(model, train_loader, optimizer, device, epochs)
    
    # Evaluate on real test set
    test_data = get_mnist(train=False)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)
    
    return evaluate_model(model, test_loader, device)


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(
    proto_results: dict,
    real_results: dict,
    config: ExperimentConfig,
) -> dict[str, Path]:
    """Create visualization plots."""
    experiment_basename = Path(__file__).stem
    output_dir = config.output_dir
    plot_paths = {}
    
    K_values = config.component_counts
    N_values = config.sample_counts
    
    # Create heatmap data
    proto_matrix = np.zeros((len(K_values), len(N_values)))
    real_matrix = np.zeros((len(N_values),))
    
    for i, K in enumerate(K_values):
        for j, N in enumerate(N_values):
            proto_matrix[i, j] = proto_results[(K, N)]['mean'] * 100
    
    for j, N in enumerate(N_values):
        real_matrix[j] = real_results[N]['mean'] * 100
    
    # Plot 1: Heatmap for prototype training
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(proto_matrix, cmap='viridis', aspect='auto')
    
    # Add text annotations
    for i in range(len(K_values)):
        for j in range(len(N_values)):
            text = ax.text(j, i, f'{proto_matrix[i, j]:.1f}',
                          ha='center', va='center', color='white', fontsize=9)
    
    ax.set_xticks(range(len(N_values)))
    ax.set_xticklabels(N_values)
    ax.set_yticks(range(len(K_values)))
    ax.set_yticklabels(K_values)
    ax.set_xlabel('N (samples per class)')
    ax.set_ylabel('K (principal components)')
    ax.set_title('Prototype-Only Training Accuracy (%)')
    plt.colorbar(im)
    
    plot_path = output_dir / f'{experiment_basename}_heatmap_proto.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    plot_paths['heatmap_proto'] = plot_path
    
    # Plot 2: Comparison curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Lines for each K value
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(K_values)))
    
    for i, K in enumerate(K_values):
        accs = [proto_results[(K, N)]['mean'] * 100 for N in N_values]
        stds = [proto_results[(K, N)]['std'] * 100 for N in N_values]
        label = f'K={K}' if K > 0 else 'K=0 (mean only)'
        ax.errorbar(N_values, accs, yerr=stds, marker='o', label=label, color=colors[i])
    
    # Add real samples baseline
    real_accs = [real_results[N]['mean'] * 100 for N in N_values]
    real_stds = [real_results[N]['std'] * 100 for N in N_values]
    ax.errorbar(N_values, real_accs, yerr=real_stds, marker='s', linestyle='--', 
                color='red', linewidth=2, label='Real samples')
    
    ax.set_xlabel('N (samples per class)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Prototype vs Real Sample Training')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # Right: Bar chart comparing proto vs real at different N
    ax = axes[1]
    x = np.arange(len(N_values))
    width = 0.35
    
    # Use K=10 for comparison (reasonable middle ground)
    K_compare = 10 if 10 in K_values else K_values[-1]
    proto_accs_k10 = [proto_results[(K_compare, N)]['mean'] * 100 for N in N_values]
    
    bars1 = ax.bar(x - width/2, proto_accs_k10, width, label=f'Prototype (K={K_compare})', color='blue', alpha=0.7)
    bars2 = ax.bar(x + width/2, real_accs, width, label='Real samples', color='red', alpha=0.7)
    
    ax.set_xlabel('N (samples per class)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title(f'Prototype (K={K_compare}) vs Real Samples')
    ax.set_xticks(x)
    ax.set_xticklabels(N_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_comparison.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    plot_paths['comparison'] = plot_path
    
    # Plot 3: K=0 (mean only) analysis
    fig, ax = plt.subplots(figsize=(8, 5))
    
    mean_only_accs = [proto_results[(0, N)]['mean'] * 100 for N in N_values]
    mean_only_stds = [proto_results[(0, N)]['std'] * 100 for N in N_values]
    
    ax.errorbar(N_values, mean_only_accs, yerr=mean_only_stds, marker='o', 
                color='purple', linewidth=2, label='K=0 (mean only)')
    ax.errorbar(N_values, real_accs, yerr=real_stds, marker='s', linestyle='--',
                color='red', linewidth=2, label='Real samples')
    
    ax.set_xlabel('N (samples per class)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Mean-Only Training vs Real Samples')
    ax.legend()
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # Add horizontal line at chance level
    ax.axhline(y=10, color='gray', linestyle=':', label='Chance (10%)')
    
    plot_path = output_dir / f'{experiment_basename}_mean_only.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    plot_paths['mean_only'] = plot_path
    
    return plot_paths


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete ablation experiment."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['prototype_only_training'],
            config={
                'component_counts': config.component_counts,
                'sample_counts': config.sample_counts,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'target_steps': config.target_steps,
                'num_seeds': config.num_seeds,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Load MNIST training data and compute prototypes
    print("\n=== Computing Prototypes from Full MNIST ===")
    train_data = get_mnist(train=True)
    
    # Use max K we need
    max_K = max(config.component_counts)
    prototype_store = PrototypeStore(n_components=max_K)
    
    for class_id in range(10):
        class_samples = get_class_samples(train_data, class_id)
        prototype_store.compute_and_store(class_id, class_samples)
        proto = prototype_store.prototypes[class_id]
        print(f"  Class {class_id}: {proto.n_samples} samples, "
              f"stored {len(proto.eigenvalues)} components")
    
    # Run ablation grid for prototype training
    print("\n=== Running Prototype Training Ablation ===")
    proto_results = {}
    
    total_runs = len(config.component_counts) * len(config.sample_counts) * config.num_seeds
    pbar = tqdm(total=total_runs, desc="Prototype training")
    
    for K in config.component_counts:
        for N in config.sample_counts:
            accs = []
            for seed in range(config.num_seeds):
                torch.manual_seed(seed)
                np.random.seed(seed)
                
                acc = train_on_prototype_samples(
                    prototype_store, N, K, device, config
                )
                accs.append(acc)
                pbar.update(1)
            
            proto_results[(K, N)] = {
                'mean': np.mean(accs),
                'std': np.std(accs),
                'runs': accs,
            }
            
            epochs = compute_epochs(N, config.batch_size, config.target_steps)
            tqdm.write(f"  K={K:2d}, N={N:3d}: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}% ({epochs} epochs)")
    
    pbar.close()
    
    # Run ablation for real sample training
    print("\n=== Running Real Sample Training Baseline ===")
    real_results = {}
    
    total_runs = len(config.sample_counts) * config.num_seeds
    pbar = tqdm(total=total_runs, desc="Real sample training")
    
    for N in config.sample_counts:
        accs = []
        for seed in range(config.num_seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            acc = train_on_real_samples(train_data, N, device, config)
            accs.append(acc)
            pbar.update(1)
        
        real_results[N] = {
            'mean': np.mean(accs),
            'std': np.std(accs),
            'runs': accs,
        }
        
        epochs = compute_epochs(N, config.batch_size, config.target_steps)
        tqdm.write(f"  N={N:3d}: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}% ({epochs} epochs)")
    
    pbar.close()
    
    # Print summary
    print("\n=== Summary ===")
    print("\nPrototype Training Results (K x N):")
    print(f"{'K':>4} |", end='')
    for N in config.sample_counts:
        print(f" N={N:3d}", end='')
    print()
    print("-" * (6 + 7 * len(config.sample_counts)))
    
    for K in config.component_counts:
        k_label = f"{K:3d}" if K > 0 else "  0*"
        print(f"{k_label} |", end='')
        for N in config.sample_counts:
            print(f" {proto_results[(K, N)]['mean']*100:5.1f}", end='')
        print()
    
    print("\n* K=0 means mean only (no variation)")
    
    print("\nReal Sample Training Baseline:")
    for N in config.sample_counts:
        print(f"  N={N:3d}: {real_results[N]['mean']*100:.1f}% ± {real_results[N]['std']*100:.1f}%")
    
    # Create visualizations
    print("\n=== Creating Visualizations ===")
    plot_paths = visualize_results(proto_results, real_results, config)
    
    # Upload to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        
        # Log final results
        for (K, N), result in proto_results.items():
            wandb_run.log({
                f'proto_K{K}_N{N}': result['mean'],
            })
        for N, result in real_results.items():
            wandb_run.log({
                f'real_N{N}': result['mean'],
            })
        
        wandb_run.finish()
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return {
        'proto_results': proto_results,
        'real_results': real_results,
        'plot_paths': plot_paths,
    }


if __name__ == "__main__":
    results = run_experiment()

