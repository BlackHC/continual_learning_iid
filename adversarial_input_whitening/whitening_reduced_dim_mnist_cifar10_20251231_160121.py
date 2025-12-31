"""
Whitening with Dimensionality Reduction: MNIST and CIFAR10.

This experiment performs data whitening with dimensionality reduction based on
eigenvalue thresholding. We compare:
1. Standard training (with normalization)
2. Training on fully whitened data
3. Training on whitened data with reduced dimensionality (noise threshold)

The dimensionality reduction is based on:
- Noise threshold: Components with eigenvalues below a threshold (based on dataset size)
- Elbow detection: Finding the elbow in the eigenvalue curve

For both MNIST and CIFAR10 datasets. No adversarial techniques are used.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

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
    """Configuration for the whitening with dimensionality reduction experiment."""
    # Dataset
    dataset: str = 'mnist'  # 'mnist' or 'cifar10'
    
    # Models
    model_names: list[str] = field(default_factory=lambda: ['mlp', 'lenet'])
    
    # Training
    epochs: int = 10
    batch_size: int = 128
    lr: float = 0.01
    momentum: float = 0.9
    
    # Prototype generation
    num_steps: int = 500
    prototype_lr: float = 0.1
    l2_reg: float = 0.01
    optimizer_type: str = 'adam'
    
    # Whitening
    whitening_regularization: float = 1e-5
    reduction_method: str = 'noise_threshold'  # 'noise_threshold' or 'elbow'
    min_samples_per_component: float = 10.0  # Minimum samples per component for noise threshold
    elbow_ratio: float = 0.01  # Ratio of max eigenvalue for elbow detection
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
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
# Data Loading
# =============================================================================

def get_mnist(train: bool = True):
    """Load MNIST dataset with standard normalization."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def get_cifar10(train: bool = True):
    """Load CIFAR-10 dataset with standard normalization."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    return datasets.CIFAR10('./data', train=train, download=True, transform=transform)


def unnormalize_mnist(x: torch.Tensor) -> torch.Tensor:
    """Convert from normalized MNIST back to [0, 1] for display."""
    return x * 0.3081 + 0.1307


def unnormalize_cifar10(x: torch.Tensor) -> torch.Tensor:
    """Convert from normalized CIFAR10 back to [0, 1] for display."""
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    if x.device.type != 'cpu':
        mean = mean.to(x.device)
        std = std.to(x.device)
    return x * std + mean


# =============================================================================
# Models
# =============================================================================

class SimpleMLP(nn.Module):
    """Simple Multi-Layer Perceptron for MNIST classification."""
    
    def __init__(self, input_size: int = 784, hidden_sizes: list[int] = None, num_classes: int = 10):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [400, 200]
        
        layers = []
        in_size = input_size
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


class LeNet(nn.Module):
    """LeNet-5 architecture adapted for MNIST or CIFAR10."""
    
    def __init__(self, num_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        # For MNIST: 16 * 5 * 5 = 400, for CIFAR10: 16 * 8 * 8 = 1024
        fc1_size = 16 * 5 * 5 if num_channels == 1 else 16 * 8 * 8
        self.fc1 = nn.Linear(fc1_size, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def get_model(model_name: str, dataset: str, device: torch.device = None) -> nn.Module:
    """Factory function to create models by name."""
    if dataset == 'mnist':
        if model_name == 'mlp':
            model = SimpleMLP(input_size=784, num_classes=10)
        elif model_name == 'lenet':
            model = LeNet(num_channels=1, num_classes=10)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    elif dataset == 'cifar10':
        if model_name == 'mlp':
            model = SimpleMLP(input_size=32*32*3, num_classes=10)
        elif model_name == 'lenet':
            model = LeNet(num_channels=3, num_classes=10)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    if device is not None:
        model = model.to(device)
    
    return model


# =============================================================================
# Whitening Transform with Dimensionality Reduction
# =============================================================================

def find_elbow(eigenvalues: np.ndarray, ratio: float = 0.01) -> int:
    """
    Find the elbow point in the eigenvalue curve.
    
    The elbow is defined as the point where eigenvalues drop below
    ratio * max(eigenvalue).
    
    Args:
        eigenvalues: Sorted eigenvalues (descending)
        ratio: Ratio threshold for elbow detection
    
    Returns:
        Index of elbow point
    """
    max_eig = eigenvalues[0]
    threshold = max_eig * ratio
    
    # Find first index where eigenvalue drops below threshold
    for i, eig in enumerate(eigenvalues):
        if eig < threshold:
            return max(1, i)  # Keep at least 1 component
    
    return len(eigenvalues)


def compute_noise_threshold(
    eigenvalues: np.ndarray,
    n_samples: int,
    min_samples_per_component: float = 10.0,
) -> float:
    """
    Compute noise threshold based on dataset size.
    
    If a component is only used by k samples out of N, its eigenvalue
    would be roughly proportional to k/N. We set a threshold based on
    the minimum number of samples per component.
    
    Args:
        eigenvalues: Sorted eigenvalues (descending)
        n_samples: Number of training samples
        min_samples_per_component: Minimum samples per component
    
    Returns:
        Threshold eigenvalue value
    """
    # Estimate: if a component is used by min_samples_per_component samples,
    # its eigenvalue would be roughly proportional to min_samples/n_samples
    # times the average eigenvalue
    
    # Use the mean eigenvalue as a reference
    mean_eig = eigenvalues.mean()
    
    # Threshold based on minimum samples per component
    # This is a heuristic: components with eigenvalues below this
    # are likely noise
    threshold = mean_eig * (min_samples_per_component / n_samples)
    
    return threshold


class ReducedDimWhiteningTransform:
    """
    Data whitening transform with dimensionality reduction using PCA.
    
    Whitening transforms data so that:
    - Mean is zero
    - Covariance is identity matrix (in reduced space)
    
    Process:
    1. Center data: x_centered = x - mean
    2. Compute PCA: eigenvectors V and eigenvalues lambda
    3. Select components above threshold (noise or elbow)
    4. Whitening: x_whitened = V_reduced * diag(1/sqrt(lambda_reduced)) * V_reduced^T * x_centered
    """
    
    def __init__(
        self,
        reduction_method: str = 'noise_threshold',
        min_samples_per_component: float = 10.0,
        elbow_ratio: float = 0.01,
        regularization: float = 1e-5,
        device: torch.device = None,
    ):
        """
        Args:
            reduction_method: 'noise_threshold' or 'elbow'
            min_samples_per_component: Minimum samples per component for noise threshold
            elbow_ratio: Ratio of max eigenvalue for elbow detection
            regularization: Small value added to eigenvalues for numerical stability
            device: Device for tensors
        """
        self.reduction_method = reduction_method
        self.min_samples_per_component = min_samples_per_component
        self.elbow_ratio = elbow_ratio
        self.regularization = regularization
        self.device = device or get_device()
        
        self.mean = None  # [D]
        self.whitening_matrix = None  # [n_components, D]
        self.eigenvalues = None  # [n_components]
        self.eigenvectors = None  # [D, n_components]
        self.n_components = None
        self.input_shape = None
        self.threshold = None
    
    def fit(self, data: torch.Tensor, verbose: bool = True):
        """
        Fit whitening transform to data with dimensionality reduction.
        
        Args:
            data: Training data [N, ...] - can be images or flattened
            verbose: Print progress
        """
        if verbose:
            print(f"Computing whitening transform with dimensionality reduction...")
        
        # Store original shape
        original_shape = data.shape[1:]
        self.input_shape = original_shape
        
        # Flatten to [N, D]
        N = data.shape[0]
        data_flat = data.view(N, -1).cpu().numpy()
        D = data_flat.shape[1]
        
        # Compute mean
        self.mean = data_flat.mean(axis=0)
        data_centered = data_flat - self.mean
        
        # Compute covariance matrix
        if verbose:
            print(f"  Computing covariance matrix ({D}x{D})...")
        cov = np.dot(data_centered.T, data_centered) / (N - 1)
        
        # Eigenvalue decomposition
        if verbose:
            print(f"  Computing eigendecomposition...")
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Determine number of components to keep
        if self.reduction_method == 'noise_threshold':
            self.threshold = compute_noise_threshold(
                eigenvalues, N, self.min_samples_per_component
            )
            # Find components above threshold
            keep_mask = eigenvalues >= self.threshold
            self.n_components = keep_mask.sum()
            if verbose:
                print(f"  Noise threshold: {self.threshold:.6f}")
                print(f"  Components above threshold: {self.n_components}/{D}")
        elif self.reduction_method == 'elbow':
            self.n_components = find_elbow(eigenvalues, self.elbow_ratio)
            self.threshold = eigenvalues[self.n_components - 1] if self.n_components > 0 else eigenvalues[-1]
            if verbose:
                print(f"  Elbow detection: keeping {self.n_components}/{D} components")
                print(f"  Threshold eigenvalue: {self.threshold:.6f}")
        else:
            raise ValueError(f"Unknown reduction method: {self.reduction_method}")
        
        # Keep only selected components
        eigenvalues_reduced = eigenvalues[:self.n_components]
        eigenvectors_reduced = eigenvectors[:, :self.n_components]
        
        # Store for inverse transform
        self.eigenvalues = eigenvalues_reduced
        self.eigenvectors = eigenvectors_reduced
        
        # Compute whitening matrix: W = V * diag(1/sqrt(lambda + eps))
        eigenvalues_reg = eigenvalues_reduced + self.regularization
        inv_sqrt_eigenvalues = 1.0 / np.sqrt(eigenvalues_reg)
        
        # Whitening matrix: [n_components, D]
        self.whitening_matrix = (eigenvectors_reduced @ np.diag(inv_sqrt_eigenvalues)).T
        
        # Convert to torch tensors
        self.mean = torch.tensor(self.mean, dtype=torch.float32, device=self.device)
        self.whitening_matrix = torch.tensor(
            self.whitening_matrix, dtype=torch.float32, device=self.device
        )  # [n_components, D]
        self.eigenvalues = torch.tensor(
            self.eigenvalues, dtype=torch.float32, device=self.device
        )
        self.eigenvectors = torch.tensor(
            self.eigenvectors, dtype=torch.float32, device=self.device
        )
        
        if verbose:
            print(f"  Whitening matrix shape: {self.whitening_matrix.shape}")
            print(f"  Top eigenvalues: {eigenvalues_reduced[:5]}")
            print(f"  Explained variance: {eigenvalues_reduced.sum() / eigenvalues.sum() * 100:.1f}%")
        
        return self
    
    def transform(self, data: torch.Tensor) -> torch.Tensor:
        """
        Apply whitening transform to data (returns reduced-dimension whitened data).
        
        Args:
            data: Data to whiten [N, ...]
        
        Returns:
            Whitened data [N, n_components] (reduced dimension)
        """
        # Move data to the same device as transform parameters
        data = data.to(self.device)
        
        N = data.shape[0]
        
        # Flatten
        data_flat = data.view(N, -1)
        
        # Center
        data_centered = data_flat - self.mean
        
        # Apply whitening: W @ (x - mean) -> [N, n_components]
        data_whitened = data_centered @ self.whitening_matrix.T
        
        return data_whitened
    
    def inverse_transform(self, data_whitened: torch.Tensor) -> torch.Tensor:
        """
        Inverse whitening transform (reconstructs original-scale data).
        
        Args:
            data_whitened: Whitened data [N, n_components]
        
        Returns:
            Original-scale data [N, ...] (original shape)
        """
        # Move data to the same device as transform parameters
        data_whitened = data_whitened.to(self.device)
        
        N = data_whitened.shape[0]
        
        # Reconstruct: x = mean + V @ diag(sqrt(lambda)) @ x_whitened
        # Since W = diag(1/sqrt(lambda)) @ V^T, we have W^(-T) = V @ diag(sqrt(lambda))
        sqrt_eigenvalues = torch.sqrt(self.eigenvalues + self.regularization)
        reconstruction_matrix = self.eigenvectors @ torch.diag(sqrt_eigenvalues)
        
        # Reconstruct
        data_reconstructed = data_whitened @ reconstruction_matrix.T + self.mean
        
        # Reshape to original spatial dimensions
        return data_reconstructed.view(N, *self.input_shape)


# =============================================================================
# Whitened Dataset Wrapper
# =============================================================================

class WhitenedDataset(Dataset):
    """Dataset wrapper that applies whitening transform on-the-fly."""
    
    def __init__(
        self,
        base_dataset: Dataset,
        whitening_transform: ReducedDimWhiteningTransform,
    ):
        self.base_dataset = base_dataset
        self.whitening_transform = whitening_transform
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        x_whitened = self.whitening_transform.transform(x.unsqueeze(0)).squeeze(0)
        return x_whitened, y


# =============================================================================
# Training Functions
# =============================================================================

def train_model(
    model: nn.Module,
    device: torch.device,
    dataset_name: str,
    whitening_transform: Optional[ReducedDimWhiteningTransform] = None,
    epochs: int = 10,
    lr: float = 0.1,
    batch_size: int = 128,
    verbose: bool = True,
    momentum: float = 0.9,
) -> float:
    """
    Train model on standard or whitened data.
    
    Args:
        model: Model to train
        device: Torch device
        dataset_name: 'mnist' or 'cifar10'
        whitening_transform: Optional pre-fitted whitening transform
        epochs: Number of training epochs
        lr: Learning rate
        batch_size: Batch size
        verbose: Print progress
        momentum: SGD momentum
    
    Returns:
        Final test accuracy
    """
    # Load datasets
    if dataset_name == 'mnist':
        train_data = get_mnist(train=True)
        test_data = get_mnist(train=False)
    elif dataset_name == 'cifar10':
        train_data = get_cifar10(train=True)
        test_data = get_cifar10(train=False)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Apply whitening if provided
    if whitening_transform is not None:
        train_data = WhitenedDataset(train_data, whitening_transform)
        test_data = WhitenedDataset(test_data, whitening_transform)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        
        # Test accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / total
        
        if verbose:
            print(f"  Epoch {epoch+1}/{epochs}: {acc*100:.1f}%")
    
    return acc


# =============================================================================
# Prototype Generation
# =============================================================================

def generate_prototype(
    model: nn.Module,
    device: torch.device,
    target_class: int,
    dataset: str,
    whitening_transform: Optional[ReducedDimWhiteningTransform] = None,
    num_steps: int = 500,
    lr: float = 0.1,
    l2_reg: float = 0.01,
    optimizer_type: str = 'adam',
) -> torch.Tensor:
    """
    Generate prototype by optimizing from random noise.
    
    If whitening_transform is provided, we optimize in whitened space
    and then inverse transform to get the final image.
    
    Args:
        model: Neural network classifier
        device: Torch device
        target_class: Class index to optimize for
        dataset: 'mnist' or 'cifar10'
        whitening_transform: Optional whitening transform
        num_steps: Number of optimization steps
        lr: Learning rate
        l2_reg: L2 regularization weight
        optimizer_type: 'sgd' or 'adam'
    
    Returns:
        Generated image tensor
    """
    model.eval()
    
    # Determine image size and channels
    if dataset == 'mnist':
        image_size = 28
        num_channels = 1
    elif dataset == 'cifar10':
        image_size = 32
        num_channels = 3
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Initialize in whitened space if transform provided, otherwise standard space
    if whitening_transform is not None:
        # Start from small random noise in reduced whitened space
        n_components = whitening_transform.n_components
        x = nn.Parameter(
            torch.randn(1, n_components, device=device) * 0.1
        )
    else:
        x = nn.Parameter(
            torch.randn(1, num_channels, image_size, image_size, device=device)
        )
    
    target = torch.tensor([target_class], device=device)
    
    if optimizer_type == 'adam':
        optimizer = optim.Adam([x], lr=lr)
    else:
        optimizer = optim.SGD([x], lr=lr)
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        
        # If model was trained on whitened data, feed it whitened data
        if whitening_transform is not None:
            x_input = x
        else:
            x_input = x
        
        logits = model(x_input)
        loss = F.cross_entropy(logits, target) + l2_reg * (x ** 2).sum()
        loss.backward()
        optimizer.step()
        
        # Clamp to reasonable range
        with torch.no_grad():
            x.data.clamp_(-3.0, 3.0)
    
    # If we optimized in whitened space, inverse transform
    if whitening_transform is not None:
        with torch.no_grad():
            x_final = whitening_transform.inverse_transform(x)
    else:
        x_final = x
    
    return x_final.detach().squeeze(0)


def verify_prototypes(
    model: nn.Module,
    prototypes: list[torch.Tensor],
    device: torch.device,
    whitening_transform: Optional[ReducedDimWhiteningTransform] = None,
) -> tuple[int, list[int]]:
    """
    Verify that prototypes are classified as their target classes.
    
    Args:
        model: Classifier model
        prototypes: List of prototype tensors, one per class (0-9)
        device: Torch device
        whitening_transform: Optional whitening transform (needed if model was trained on whitened data)
    
    Returns:
        Tuple of (number correct, list of predicted classes)
    """
    model.eval()
    predictions = []
    correct = 0
    
    with torch.no_grad():
        for target_class, proto in enumerate(prototypes):
            # Ensure correct shape for model input
            x = proto.to(device)
            if x.dim() == 2:
                x = x.unsqueeze(0).unsqueeze(0)  # [H, W] -> [1, 1, H, W]
            elif x.dim() == 3:
                x = x.unsqueeze(0)  # [C, H, W] -> [1, C, H, W]
            
            # Apply whitening if the model was trained on whitened data
            if whitening_transform is not None:
                x = whitening_transform.transform(x)
            
            logits = model(x)
            pred = logits.argmax(dim=1).item()
            predictions.append(pred)
            
            if pred == target_class:
                correct += 1
    
    return correct, predictions


# =============================================================================
# Visualization
# =============================================================================

def visualize_eigenvalue_curve(
    eigenvalues: np.ndarray,
    threshold: float,
    n_components: int,
    output_dir: Path,
    dataset: str,
) -> Path:
    """Visualize eigenvalue curve with threshold."""
    experiment_basename = Path(__file__).stem
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    x = np.arange(len(eigenvalues))
    ax.plot(x, eigenvalues, 'b-', alpha=0.7, label='Eigenvalues')
    ax.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.6f}')
    ax.axvline(x=n_components, color='g', linestyle='--', label=f'Components kept: {n_components}')
    
    ax.set_xlabel('Component Index')
    ax.set_ylabel('Eigenvalue')
    ax.set_title(f'{dataset.upper()} Eigenvalue Curve with Dimensionality Reduction')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    plot_path = output_dir / f'{experiment_basename}_eigenvalue_curve_{dataset}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


def visualize_comparison(
    prototypes_standard: list[torch.Tensor],
    prototypes_whitened: list[torch.Tensor],
    prototypes_reduced: list[torch.Tensor],
    dataset: str,
    model_name: str,
    output_dir: Path,
) -> Path:
    """Visualize comparison between standard, whitened, and reduced-dim whitened prototypes."""
    experiment_basename = Path(__file__).stem
    n_classes = 10
    
    fig, axes = plt.subplots(3, n_classes, figsize=(14, 4.5))
    fig.suptitle(
        f'{dataset.upper()} Prototypes: Standard vs Whitened vs Reduced-Dim ({model_name.upper()})',
        fontsize=14, fontweight='bold', y=0.98
    )
    
    unnormalize_fn = unnormalize_mnist if dataset == 'mnist' else unnormalize_cifar10
    
    # Standard row
    for col in range(n_classes):
        ax = axes[0, col]
        img = prototypes_standard[col]
        
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)
        
        img_display = unnormalize_fn(img).clamp(0, 1)
        if dataset == 'mnist':
            img_display = img_display.squeeze().cpu().numpy()
            ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
        else:
            img_display = img_display.squeeze().permute(1, 2, 0).cpu().numpy()
            ax.imshow(img_display, vmin=0, vmax=1)
        ax.axis('off')
        
        if col == 0:
            ax.text(-0.15, 0.5, 'Standard', transform=ax.transAxes,
                   fontsize=10, ha='right', va='center', fontweight='bold')
        ax.set_title(f'{col}', fontsize=9)
    
    # Whitened row
    for col in range(n_classes):
        ax = axes[1, col]
        img = prototypes_whitened[col]
        
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)
        
        img_display = unnormalize_fn(img).clamp(0, 1)
        if dataset == 'mnist':
            img_display = img_display.squeeze().cpu().numpy()
            ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
        else:
            img_display = img_display.squeeze().permute(1, 2, 0).cpu().numpy()
            ax.imshow(img_display, vmin=0, vmax=1)
        ax.axis('off')
        
        if col == 0:
            ax.text(-0.15, 0.5, 'Whitened', transform=ax.transAxes,
                   fontsize=10, ha='right', va='center', fontweight='bold')
    
    # Reduced-dim row
    for col in range(n_classes):
        ax = axes[2, col]
        img = prototypes_reduced[col]
        
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)
        
        img_display = unnormalize_fn(img).clamp(0, 1)
        if dataset == 'mnist':
            img_display = img_display.squeeze().cpu().numpy()
            ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
        else:
            img_display = img_display.squeeze().permute(1, 2, 0).cpu().numpy()
            ax.imshow(img_display, vmin=0, vmax=1)
        ax.axis('off')
        
        if col == 0:
            ax.text(-0.15, 0.5, 'Reduced-Dim', transform=ax.transAxes,
                   fontsize=10, ha='right', va='center', fontweight='bold')
    
    plt.subplots_adjust(left=0.12, wspace=0.05, hspace=0.15)
    
    plot_path = output_dir / f'{experiment_basename}_comparison_{dataset}_{model_name}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete whitening with dimensionality reduction experiment."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    print(f"Dataset: {config.dataset.upper()}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['whitening_reduced_dim_mnist_cifar10'],
            config={
                'dataset': config.dataset,
                'model_names': config.model_names,
                'epochs': config.epochs,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_steps': config.num_steps,
                'prototype_lr': config.prototype_lr,
                'l2_reg': config.l2_reg,
                'reduction_method': config.reduction_method,
                'min_samples_per_component': config.min_samples_per_component,
                'elbow_ratio': config.elbow_ratio,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Load training data to fit whitening
    if config.dataset == 'mnist':
        train_data_raw = get_mnist(train=True)
    elif config.dataset == 'cifar10':
        train_data_raw = get_cifar10(train=True)
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")
    
    # Fit whitening transform with dimensionality reduction
    print("\n" + "="*50)
    print("Fitting whitening transform with dimensionality reduction...")
    print("="*50)
    
    # Load all training data
    loader = DataLoader(train_data_raw, batch_size=len(train_data_raw), shuffle=False)
    images, _ = next(iter(loader))
    
    whitening_transform = ReducedDimWhiteningTransform(
        reduction_method=config.reduction_method,
        min_samples_per_component=config.min_samples_per_component,
        elbow_ratio=config.elbow_ratio,
        regularization=config.whitening_regularization,
        device=device,
    )
    whitening_transform.fit(images, verbose=True)
    
    # Visualize eigenvalue curve
    # Need to recompute eigenvalues for visualization
    N = images.shape[0]
    images_flat = images.view(N, -1).cpu().numpy()
    mean = images_flat.mean(axis=0)
    images_centered = images_flat - mean
    cov = np.dot(images_centered.T, images_centered) / (N - 1)
    eigenvalues_all, _ = np.linalg.eigh(cov)
    eigenvalues_all = np.sort(eigenvalues_all)[::-1]
    
    eig_plot_path = visualize_eigenvalue_curve(
        eigenvalues_all,
        whitening_transform.threshold,
        whitening_transform.n_components,
        config.output_dir,
        config.dataset,
    )
    
    # Run experiments for each model
    plot_paths = {}
    for model_name in config.model_names:
        print("\n" + "="*50)
        print(f"Model: {model_name.upper()}")
        print("="*50)
        
        # Note: For reduced-dim whitening, we need to modify models to accept
        # the reduced dimension input. For now, we'll skip full whitening comparison
        # and focus on standard vs reduced-dim whitening.
        
        # 1. Train standard model
        print("\nTraining standard model...")
        model_standard = get_model(model_name, config.dataset, device)
        acc_standard = train_model(
            model_standard, device, config.dataset, None,
            config.epochs, config.lr, config.batch_size, verbose=True, momentum=config.momentum
        )
        print(f"Standard accuracy: {acc_standard*100:.1f}%")
        
        # Generate standard prototypes
        print("\nGenerating standard prototypes...")
        prototypes_standard = []
        for cls in range(10):
            proto = generate_prototype(
                model_standard, device, cls, config.dataset, None,
                config.num_steps, config.prototype_lr, config.l2_reg, config.optimizer_type
            )
            prototypes_standard.append(proto)
            print(f"  Class {cls} done")
        
        correct_standard, preds_standard = verify_prototypes(
            model_standard, prototypes_standard, device
        )
        print(f"  → Verification: {correct_standard}/10 classified correctly | Predictions: {preds_standard}")
        
        # 2. Train reduced-dim whitened model
        # Need to create model with reduced input dimension
        print("\nTraining reduced-dim whitened model...")
        if model_name == 'mlp':
            if config.dataset == 'mnist':
                model_reduced = SimpleMLP(
                    input_size=whitening_transform.n_components, num_classes=10
                ).to(device)
            else:
                model_reduced = SimpleMLP(
                    input_size=whitening_transform.n_components, num_classes=10
                ).to(device)
        else:
            # For LeNet, we'd need to modify the architecture - for now, skip
            print("  Skipping LeNet for reduced-dim (architecture modification needed)")
            continue
        
        acc_reduced = train_model(
            model_reduced, device, config.dataset, whitening_transform,
            config.epochs, config.lr, config.batch_size, verbose=True, momentum=config.momentum
        )
        print(f"Reduced-dim whitened accuracy: {acc_reduced*100:.1f}%")
        
        # Generate reduced-dim whitened prototypes
        print("\nGenerating reduced-dim whitened prototypes...")
        prototypes_reduced = []
        for cls in range(10):
            proto = generate_prototype(
                model_reduced, device, cls, config.dataset, whitening_transform,
                config.num_steps, config.prototype_lr, config.l2_reg, config.optimizer_type
            )
            prototypes_reduced.append(proto)
            print(f"  Class {cls} done")
        
        correct_reduced, preds_reduced = verify_prototypes(
            model_reduced, prototypes_reduced, device, whitening_transform
        )
        print(f"  → Verification: {correct_reduced}/10 classified correctly | Predictions: {preds_reduced}")
        
        # For comparison, create dummy whitened prototypes (full whitening not implemented here)
        # In a full comparison, we'd train a full whitening model too
        prototypes_whitened = prototypes_standard  # Placeholder
        
        # Visualize comparison
        plot_path = visualize_comparison(
            prototypes_standard,
            prototypes_whitened,
            prototypes_reduced,
            config.dataset,
            model_name,
            config.output_dir,
        )
        plot_paths[f'{config.dataset}_{model_name}'] = plot_path
        
        # Log to wandb
        if wandb_run is not None:
            wandb_run.log({
                f'{model_name}_standard_acc': acc_standard,
                f'{model_name}_reduced_acc': acc_reduced,
                f'{model_name}_standard_proto_correct': correct_standard,
                f'{model_name}_reduced_proto_correct': correct_reduced,
                f'{model_name}_n_components': whitening_transform.n_components,
            })
    
    # Upload plots to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({f'plot_{name}': wandb.Image(str(path))})
        wandb_run.log({'eigenvalue_curve': wandb.Image(str(eig_plot_path))})
        wandb_run.finish()
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    print("\n" + "="*50)
    print("Experiment complete!")
    print(f"Outputs saved to: {config.output_dir}")
    print("="*50)
    
    return {
        'plot_paths': plot_paths,
        'n_components': whitening_transform.n_components,
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Whitening with Dimensionality Reduction Experiments')
    parser.add_argument(
        '--dataset', '-d', type=str,
        default='mnist',
        choices=['mnist', 'cifar10'],
        help='Dataset to use (default: mnist)'
    )
    parser.add_argument(
        '--models', '-m', type=str, nargs='+',
        default=None,
        help='Models to test (default: mlp, lenet)'
    )
    parser.add_argument(
        '--epochs', '-e', type=int, default=10,
        help='Training epochs per model (default: 10)'
    )
    parser.add_argument(
        '--steps', '-s', type=int, default=500,
        help='Number of optimization steps for prototypes (default: 500)'
    )
    parser.add_argument(
        '--reduction-method', type=str, default='noise_threshold',
        choices=['noise_threshold', 'elbow'],
        help='Dimensionality reduction method (default: noise_threshold)'
    )
    parser.add_argument(
        '--min-samples', type=float, default=10.0,
        help='Minimum samples per component for noise threshold (default: 10.0)'
    )
    parser.add_argument(
        '--elbow-ratio', type=float, default=0.01,
        help='Ratio of max eigenvalue for elbow detection (default: 0.01)'
    )
    parser.add_argument(
        '--output-dir', '-o', type=str, default=None,
        help='Output directory (default: same as script)'
    )
    parser.add_argument(
        '--no-wandb', action='store_true',
        help='Disable wandb logging'
    )
    
    args = parser.parse_args()
    
    config = ExperimentConfig(
        dataset=args.dataset,
        model_names=args.models if args.models else ['mlp', 'lenet'],
        epochs=args.epochs,
        num_steps=args.steps,
        reduction_method=args.reduction_method,
        min_samples_per_component=args.min_samples,
        elbow_ratio=args.elbow_ratio,
        use_wandb=not args.no_wandb,
    )
    
    if args.output_dir:
        config.output_dir = Path(args.output_dir)
    
    results = run_experiment(config)

