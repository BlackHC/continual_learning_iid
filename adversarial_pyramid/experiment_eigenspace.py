"""
Eigenspace Prototype Generation Experiment.

Instead of optimizing pixels directly, we:
1. Compute PCA eigenspace of MNIST training data
2. Optimize coefficients in this eigenspace
3. Use eigenvalues to modulate the optimization (prefer high-variance directions)

This constrains generated prototypes to lie in the data manifold.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .models import get_model
from .experiment import (
    get_mnist,
    get_device,
    train_model,
    verify_prototypes,
    unnormalize,
)


# =============================================================================
# Eigenspace Computation
# =============================================================================


class MNISTEigenspace:
    """
    PCA eigenspace for MNIST data.
    
    Computes eigenvectors from training data and provides methods to
    project to/from eigenspace.
    """
    
    def __init__(
        self,
        n_components: int = 100,
        device: torch.device = None,
    ):
        self.n_components = n_components
        self.device = device or get_device()
        
        self.mean = None  # [784]
        self.components = None  # [n_components, 784]
        self.eigenvalues = None  # [n_components]
        self.explained_variance_ratio = None
        
    def fit(self, verbose: bool = True):
        """Compute PCA from MNIST training data."""
        if verbose:
            print(f"Computing PCA with {self.n_components} components...")
        
        # Load all training data
        train_data = get_mnist(train=True)
        loader = DataLoader(train_data, batch_size=len(train_data), shuffle=False)
        images, _ = next(iter(loader))
        
        # Flatten to [N, 784]
        X = images.view(images.size(0), -1).numpy()
        
        # Compute mean
        self.mean = X.mean(axis=0)
        X_centered = X - self.mean
        
        # Compute covariance matrix and eigen decomposition
        # Use SVD for numerical stability
        if verbose:
            print("  Computing SVD...")
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        
        # Eigenvalues from singular values
        eigenvalues = (S ** 2) / (len(X) - 1)
        
        # Take top n_components
        self.components = Vt[:self.n_components]  # [n_components, 784]
        self.eigenvalues = eigenvalues[:self.n_components]
        
        # Explained variance ratio
        total_var = eigenvalues.sum()
        explained_var_ratio = self.eigenvalues / total_var
        
        if verbose:
            cumsum = np.cumsum(explained_var_ratio)
        
        # Convert to torch tensors on device
        self.mean = torch.tensor(self.mean, dtype=torch.float32, device=self.device)
        self.components = torch.tensor(self.components, dtype=torch.float32, device=self.device)
        self.eigenvalues = torch.tensor(self.eigenvalues, dtype=torch.float32, device=self.device)
        self.explained_variance_ratio = torch.tensor(explained_var_ratio, dtype=torch.float32, device=self.device)
        
        if verbose:
            print(f"  Explained variance: {cumsum[-1]*100:.1f}% with {self.n_components} components")
            print(f"  Top eigenvalues: {self.eigenvalues[:5].cpu().numpy()}")
        
        return self
    
    def to_eigenspace(self, images: torch.Tensor) -> torch.Tensor:
        """
        Project images to eigenspace coefficients.
        
        Args:
            images: [batch, 1, 28, 28] or [batch, 784]
        
        Returns:
            coefficients: [batch, n_components]
        """
        if images.dim() == 4:
            images = images.view(images.size(0), -1)
        
        # Center and project
        centered = images - self.mean
        coefficients = centered @ self.components.T
        return coefficients
    
    def from_eigenspace(self, coefficients: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct images from eigenspace coefficients.
        
        Args:
            coefficients: [batch, n_components]
        
        Returns:
            images: [batch, 1, 28, 28]
        """
        # Reconstruct and add mean
        flat = coefficients @ self.components + self.mean
        return flat.view(-1, 1, 28, 28)
    
    def get_eigenvalue_weights(self, mode: str = 'sqrt') -> torch.Tensor:
        """
        Get weights based on eigenvalues for regularization.
        
        Args:
            mode: 'linear', 'sqrt', 'log', or 'uniform'
        
        Returns:
            weights: [n_components] normalized weights
        """
        if mode == 'linear':
            weights = self.eigenvalues
        elif mode == 'sqrt':
            weights = torch.sqrt(self.eigenvalues)
        elif mode == 'log':
            weights = torch.log1p(self.eigenvalues)
        elif mode == 'uniform':
            weights = torch.ones_like(self.eigenvalues)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Normalize so weights sum to n_components
        weights = weights / weights.mean()
        return weights
    
    def clip_to_valid_image(
        self,
        coefficients: torch.Tensor,
        min_val: float = -2.5,
        max_val: float = 2.5,
    ) -> torch.Tensor:
        """
        Project coefficients so the reconstructed image has valid pixel values.
        
        Process:
        1. Reconstruct image from coefficients
        2. Clip pixel values to valid range (in normalized MNIST space)
        3. Project clipped image back to eigenspace
        
        Note: The clipped image may not be exactly representable in the
        eigenspace (since we only keep n_components), so there may be
        some residual. This is effectively projecting onto the intersection
        of the eigenspace and the valid pixel hypercube.
        
        Args:
            coefficients: [batch, n_components] eigenspace coefficients
            min_val: Minimum valid pixel value (normalized space, ~-0.4 for MNIST)
            max_val: Maximum valid pixel value (normalized space, ~2.8 for MNIST)
        
        Returns:
            clipped_coefficients: [batch, n_components] projected coefficients
        """
        # Reconstruct image
        image = self.from_eigenspace(coefficients)  # [batch, 1, 28, 28]
        
        # Clip to valid range
        image_clipped = torch.clamp(image, min_val, max_val)
        
        # Project back to eigenspace
        clipped_coefficients = self.to_eigenspace(image_clipped)
        
        return clipped_coefficients
    
    def get_valid_pixel_bounds(self) -> tuple[float, float]:
        """
        Get the valid pixel value bounds in normalized MNIST space.
        
        MNIST normalization: (x - 0.1307) / 0.3081
        So pixel 0 -> -0.4242, pixel 1 -> 2.8215
        
        Returns:
            (min_val, max_val) in normalized space
        """
        # For normalized MNIST: mean=0.1307, std=0.3081
        min_val = (0.0 - 0.1307) / 0.3081  # ~-0.424
        max_val = (1.0 - 0.1307) / 0.3081  # ~2.821
        return min_val, max_val


# =============================================================================
# Eigenspace Generators
# =============================================================================


def _create_optimizer(
    params: list[torch.Tensor],
    optimizer_type: str,
    lr: float,
) -> optim.Optimizer:
    """Create an optimizer for parameters."""
    if optimizer_type == 'sgd':
        return optim.SGD(params, lr=lr)
    elif optimizer_type == 'adam':
        return optim.Adam(params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}. Use 'sgd' or 'adam'.")


def generate_prototype_eigenspace(
    model: nn.Module,
    eigenspace: MNISTEigenspace,
    target_class: int,
    num_steps: int = 500,
    lr: float = 0.01,
    eigenvalue_reg: float = 0.01,
    eigenvalue_mode: str = 'sqrt',
    optimizer_type: str = 'adam',
    clip_pixels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate prototype by optimizing eigenspace coefficients.
    
    The regularization is weighted by eigenvalues, so coefficients for
    high-variance directions are less penalized (more encouraged).
    
    Args:
        model: Neural network classifier
        eigenspace: Fitted MNISTEigenspace
        target_class: Class index to optimize for
        num_steps: Number of optimization steps
        lr: Learning rate
        eigenvalue_reg: Base regularization strength
        eigenvalue_mode: How to weight by eigenvalues ('sqrt', 'linear', 'log', 'uniform')
        optimizer_type: 'sgd' or 'adam'
        clip_pixels: If True, project coefficients to ensure valid pixel values
    
    Returns:
        image: Generated image [1, 28, 28]
        coefficients: Final eigenspace coefficients [n_components]
    """
    model.eval()
    device = eigenspace.device
    
    # Get valid pixel bounds for clipping
    min_val, max_val = eigenspace.get_valid_pixel_bounds()
    
    # Initialize coefficients with random values scaled by sqrt(eigenvalue)
    # Zero init = mean image, which tends to be classified as 8
    # Scale by eigenvalues so initialization has appropriate energy in each direction
    eig_scale = torch.sqrt(eigenspace.eigenvalues)
    init_coeffs = torch.randn(1, eigenspace.n_components, device=device) * eig_scale * 0.5
    if clip_pixels:
        init_coeffs = eigenspace.clip_to_valid_image(init_coeffs, min_val=min_val, max_val=max_val)
    coefficients = nn.Parameter(init_coeffs)
    target = torch.tensor([target_class], device=device)
    
    # Eigenvalue-based weights for regularization
    # Higher eigenvalue = less regularization = more freedom
    eig_weights = eigenspace.get_eigenvalue_weights(mode=eigenvalue_mode)
    # Invert so that high eigenvalue -> low penalty
    reg_weights = 1.0 / (eig_weights + 1e-8)
    reg_weights = reg_weights / reg_weights.mean()  # Normalize
    
    optimizer = _create_optimizer([coefficients], optimizer_type, lr)
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        
        # Reconstruct image from coefficients
        image = eigenspace.from_eigenspace(coefficients)
        
        logits = model(image)
        
        # Cross-entropy loss + eigenvalue-weighted regularization
        # Penalize coefficients more for low-eigenvalue (noise) directions
        ce_loss = F.cross_entropy(logits, target)
        reg_loss = eigenvalue_reg * (reg_weights * coefficients.squeeze() ** 2).sum()
        loss = ce_loss + reg_loss
        
        loss.backward()
        optimizer.step()
        
        # Project coefficients to ensure valid pixel values
        if clip_pixels:
            with torch.no_grad():
                coefficients.data = eigenspace.clip_to_valid_image(
                    coefficients.data, min_val=min_val, max_val=max_val
                )
    
    # Final reconstruction
    with torch.no_grad():
        final_image = eigenspace.from_eigenspace(coefficients)
    
    return final_image.squeeze(0), coefficients.detach().squeeze(0)


def generate_prototype_eigenspace_multiscale(
    model: nn.Module,
    eigenspace: MNISTEigenspace,
    target_class: int,
    num_steps: int = 500,
    lr: float = 0.01,
    eigenvalue_reg: float = 0.01,
    n_scales: int = 4,
    optimizer_type: str = 'adam',
    clip_pixels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate prototype using coarse-to-fine in eigenspace.
    
    Start by only optimizing the top-k eigenvector coefficients,
    then progressively add more.
    
    Args:
        model: Neural network classifier
        eigenspace: Fitted MNISTEigenspace
        target_class: Class index to optimize for
        num_steps: Total optimization steps
        lr: Learning rate
        eigenvalue_reg: Regularization strength
        n_scales: Number of coarse-to-fine stages
        optimizer_type: 'sgd' or 'adam'
        clip_pixels: If True, project coefficients to ensure valid pixel values
    
    Returns:
        image: Generated image [1, 28, 28]
        coefficients: Final eigenspace coefficients [n_components]
    """
    model.eval()
    device = eigenspace.device
    
    n_components = eigenspace.n_components
    steps_per_scale = num_steps // n_scales
    
    # Get valid pixel bounds for clipping
    min_val, max_val = eigenspace.get_valid_pixel_bounds()
    
    # Define component subsets for each scale
    # e.g., [10, 25, 50, 100] for 4 scales with 100 total components
    scale_sizes = [max(50, n_components * (i + 1) // n_scales) for i in range(n_scales)]
    scale_sizes[-1] = n_components  # Ensure last scale uses all
    
    # Initialize with eigenvalue-scaled random values (zero = mean image = bad starting point)
    eig_scale = torch.sqrt(eigenspace.eigenvalues)
    init_coeffs = torch.randn(1, n_components, device=device) * eig_scale * 0.5
    if clip_pixels:
        init_coeffs = eigenspace.clip_to_valid_image(init_coeffs, min_val=min_val, max_val=max_val)
    coefficients = nn.Parameter(init_coeffs)
    target = torch.tensor([target_class], device=device)
    
    # Regularization weights
    eig_weights = eigenspace.get_eigenvalue_weights(mode='sqrt')
    reg_weights = 1.0 / (eig_weights + 1e-8)
    reg_weights = reg_weights / reg_weights.mean()
    
    for scale_idx, active_size in enumerate(scale_sizes):
        # Create mask for active components
        mask = torch.zeros(n_components, device=device)
        mask[:active_size] = 1.0
        
        optimizer = _create_optimizer([coefficients], optimizer_type, lr)
        
        for _ in range(steps_per_scale):
            optimizer.zero_grad()
            
            # Apply mask to only use active components
            masked_coeffs = coefficients * mask
            image = eigenspace.from_eigenspace(masked_coeffs)
            
            logits = model(image)
            
            ce_loss = F.cross_entropy(logits, target)
            reg_loss = eigenvalue_reg * (reg_weights * masked_coeffs.squeeze() ** 2).sum()
            loss = ce_loss + reg_loss
            
            loss.backward()
            
            # Zero gradients for inactive components
            with torch.no_grad():
                coefficients.grad *= mask
            
            optimizer.step()
            
            # Project coefficients to ensure valid pixel values
            if clip_pixels:
                with torch.no_grad():
                    clipped = eigenspace.clip_to_valid_image(
                        coefficients.data, min_val=min_val, max_val=max_val
                    )
                    # Only update active components
                    coefficients.data = coefficients.data * (1 - mask) + clipped * mask
    
    # Final reconstruction with all components
    with torch.no_grad():
        final_image = eigenspace.from_eigenspace(coefficients)
    
    return final_image.squeeze(0), coefficients.detach().squeeze(0)


def generate_prototype_eigenspace_weighted_init(
    model: nn.Module,
    eigenspace: MNISTEigenspace,
    target_class: int,
    num_steps: int = 500,
    lr: float = 0.01,
    eigenvalue_reg: float = 0.01,
    init_scale: float = 1.0,
    optimizer_type: str = 'adam',
    clip_pixels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate prototype with eigenvalue-weighted initialization.
    
    Initialize coefficients with scale proportional to sqrt(eigenvalue),
    so the initial image has more energy in principal directions.
    
    Args:
        model: Neural network classifier
        eigenspace: Fitted MNISTEigenspace
        target_class: Class index to optimize for
        num_steps: Number of optimization steps
        lr: Learning rate
        eigenvalue_reg: Regularization strength
        init_scale: Overall scale for initialization
        optimizer_type: 'sgd' or 'adam'
        clip_pixels: If True, project coefficients to ensure valid pixel values
    
    Returns:
        image: Generated image [1, 28, 28]
        coefficients: Final eigenspace coefficients [n_components]
    """
    model.eval()
    device = eigenspace.device
    
    # Get valid pixel bounds for clipping
    min_val, max_val = eigenspace.get_valid_pixel_bounds()
    
    # Initialize with eigenvalue-weighted random values
    # Higher eigenvalue components get larger initial values
    eig_weights = eigenspace.get_eigenvalue_weights(mode='sqrt')
    init_coeffs = torch.randn(1, eigenspace.n_components, device=device)
    init_coeffs = init_coeffs * eig_weights * init_scale
    
    # Clip initial coefficients to valid range
    if clip_pixels:
        init_coeffs = eigenspace.clip_to_valid_image(init_coeffs, min_val=min_val, max_val=max_val)
    
    coefficients = nn.Parameter(init_coeffs)
    target = torch.tensor([target_class], device=device)
    
    # Regularization weights
    reg_weights = 1.0 / (eig_weights + 1e-8)
    reg_weights = reg_weights / reg_weights.mean()
    
    optimizer = _create_optimizer([coefficients], optimizer_type, lr)
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        
        image = eigenspace.from_eigenspace(coefficients)
        logits = model(image)
        
        ce_loss = F.cross_entropy(logits, target)
        reg_loss = eigenvalue_reg * (reg_weights * coefficients.squeeze() ** 2).sum()
        loss = ce_loss + reg_loss
        
        loss.backward()
        optimizer.step()
        
        # Project coefficients to ensure valid pixel values
        if clip_pixels:
            with torch.no_grad():
                coefficients.data = eigenspace.clip_to_valid_image(
                    coefficients.data, min_val=min_val, max_val=max_val
                )
    
    with torch.no_grad():
        final_image = eigenspace.from_eigenspace(coefficients)
    
    return final_image.squeeze(0), coefficients.detach().squeeze(0)


# =============================================================================
# Visualization
# =============================================================================


def visualize_eigenspace_prototypes(
    results: dict[str, list[torch.Tensor]],
    title: str = "Eigenspace Prototypes",
    save_path: Optional[Path] = None,
):
    """Visualize prototypes from eigenspace generation."""
    n_methods = len(results)
    n_classes = 10
    
    fig, axes = plt.subplots(n_methods, n_classes, figsize=(14, 1.5 * n_methods))
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
    if n_methods == 1:
        axes = axes.reshape(1, -1)
    
    for row, (method_name, class_prototypes) in enumerate(results.items()):
        for col in range(n_classes):
            ax = axes[row, col]
            img = class_prototypes[col]
            
            if img.dim() == 3:
                img = img.squeeze(0)
            
            img_display = unnormalize(img.cpu()).clamp(0, 1).numpy()
            ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            
            if row == 0:
                ax.set_title(f'{col}', fontsize=10)
            
            if col == 0:
                ax.text(-0.15, 0.5, method_name, transform=ax.transAxes,
                       fontsize=9, ha='right', va='center', fontweight='bold')
    
    plt.subplots_adjust(left=0.15, wspace=0.05, hspace=0.15)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def visualize_eigenvectors(
    eigenspace: MNISTEigenspace,
    n_show: int = 20,
    save_path: Optional[Path] = None,
):
    """Visualize top eigenvectors and their eigenvalues."""
    n_cols = 5
    n_rows = (n_show + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.5 * n_rows))
    fig.suptitle('Top PCA Eigenvectors (Principal Components)', fontsize=14, fontweight='bold')
    
    axes = axes.flatten()
    
    for i in range(n_show):
        ax = axes[i]
        
        # Get eigenvector and reshape to image
        eigenvec = eigenspace.components[i].cpu().numpy().reshape(28, 28)
        eigenval = eigenspace.eigenvalues[i].cpu().item()
        var_ratio = eigenspace.explained_variance_ratio[i].cpu().item()
        
        # Normalize for display
        vmax = np.abs(eigenvec).max()
        ax.imshow(eigenvec, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_title(f'PC{i+1}\nλ={eigenval:.1f} ({var_ratio*100:.1f}%)', fontsize=9)
        ax.axis('off')
    
    # Hide unused axes
    for i in range(n_show, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def visualize_coefficient_distribution(
    all_coefficients: dict[str, list[torch.Tensor]],
    eigenspace: MNISTEigenspace,
    save_path: Optional[Path] = None,
):
    """Visualize how coefficients are distributed across eigenvectors."""
    n_methods = len(all_coefficients)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4))
    fig.suptitle('Coefficient Magnitude by Eigenvector Index', fontsize=14, fontweight='bold')
    
    if n_methods == 1:
        axes = [axes]
    
    for ax, (method_name, coeff_list) in zip(axes, all_coefficients.items()):
        # Stack all class coefficients
        all_coeffs = torch.stack(coeff_list)  # [10, n_components]
        mean_abs = all_coeffs.abs().mean(dim=0).cpu().numpy()
        std_abs = all_coeffs.abs().std(dim=0).cpu().numpy()
        
        x = np.arange(len(mean_abs))
        ax.bar(x, mean_abs, alpha=0.7, label='Mean |coeff|')
        ax.fill_between(x, mean_abs - std_abs, mean_abs + std_abs, alpha=0.3)
        
        # Overlay eigenvalue scale
        ax2 = ax.twinx()
        eig_vals = eigenspace.eigenvalues.cpu().numpy()
        ax2.plot(x, eig_vals, 'r-', alpha=0.5, label='Eigenvalue')
        ax2.set_ylabel('Eigenvalue', color='r')
        
        ax.set_xlabel('Eigenvector Index')
        ax.set_ylabel('Mean |Coefficient|')
        ax.set_title(method_name)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


# =============================================================================
# Main Experiment
# =============================================================================


def run_eigenspace_experiment(
    output_dir: Path,
    model_names: list[str] = None,
    n_components: int = 100,
    num_steps: int = 300,
    epochs: int = 5,
    verbose: bool = True,
):
    """
    Run the eigenspace prototype generation experiment.
    
    Args:
        output_dir: Directory to save outputs
        model_names: Models to test (default: ['mlp', 'lenet'])
        n_components: Number of PCA components
        num_steps: Optimization steps for generators
        epochs: Training epochs for models
        verbose: Print progress
    """
    if model_names is None:
        model_names = ['mlp', 'lenet']
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Compute eigenspace
    eigenspace = MNISTEigenspace(n_components=n_components, device=device)
    eigenspace.fit(verbose=True)
    
    # Visualize eigenvectors
    visualize_eigenvectors(eigenspace, n_show=20, save_path=output_dir / 'eigenvectors.png')
    
    for model_name in model_names:
        print(f"\n{'='*50}")
        print(f"Model: {model_name.upper()}")
        print('='*50)
        
        # Initialize and train model
        model = get_model(model_name, device)
        print(f"Training {model_name}...")
        acc = train_model(model, device, epochs=epochs, verbose=verbose)
        print(f"Final accuracy: {acc*100:.1f}%")
        
        results = {}
        all_coefficients = {}
        
        # Generator 1: Basic eigenspace
        print("\nGenerating: Eigenspace (basic)...")
        protos, coeffs = [], []
        for cls in range(10):
            img, coef = generate_prototype_eigenspace(
                model, eigenspace, cls, num_steps=num_steps,
                lr=0.01, eigenvalue_reg=0.01, optimizer_type='adam'
            )
            protos.append(img)
            coeffs.append(coef)
            if verbose:
                print(f"  Class {cls} done")
        results['Eigenspace'] = protos
        all_coefficients['Eigenspace'] = coeffs
        correct, preds = verify_prototypes(model, protos, device)
        print(f"  → Verification: {correct}/10 classified correctly | Predictions: {preds}")
        
        # Generator 2: Eigenspace with weighted init
        print("\nGenerating: Eigenspace (weighted init)...")
        protos, coeffs = [], []
        for cls in range(10):
            img, coef = generate_prototype_eigenspace_weighted_init(
                model, eigenspace, cls, num_steps=num_steps,
                lr=0.01, eigenvalue_reg=0.01, init_scale=1.0, optimizer_type='adam'
            )
            protos.append(img)
            coeffs.append(coef)
            if verbose:
                print(f"  Class {cls} done")
        results['Eig-WeightedInit'] = protos
        all_coefficients['Eig-WeightedInit'] = coeffs
        correct, preds = verify_prototypes(model, protos, device)
        print(f"  → Verification: {correct}/10 classified correctly | Predictions: {preds}")
        
        # Generator 3: Eigenspace multiscale (coarse-to-fine)
        print("\nGenerating: Eigenspace (multiscale)...")
        protos, coeffs = [], []
        for cls in range(10):
            img, coef = generate_prototype_eigenspace_multiscale(
                model, eigenspace, cls, num_steps=num_steps,
                lr=0.01, eigenvalue_reg=0.01, n_scales=n_components, optimizer_type='adam'
            )
            protos.append(img)
            coeffs.append(coef)
            if verbose:
                print(f"  Class {cls} done")
        results['Eig-Multiscale'] = protos
        all_coefficients['Eig-Multiscale'] = coeffs
        correct, preds = verify_prototypes(model, protos, device)
        print(f"  → Verification: {correct}/10 classified correctly | Predictions: {preds}")
        
        # Generator 4: Different eigenvalue regularization modes
        for mode in ['uniform', 'linear', 'sqrt', 'log']:
            print(f"\nGenerating: Eigenspace (reg={mode})...")
            protos, coeffs = [], []
            for cls in range(10):
                img, coef = generate_prototype_eigenspace(
                    model, eigenspace, cls, num_steps=num_steps,
                    lr=0.01, eigenvalue_reg=0.01, eigenvalue_mode=mode,
                    optimizer_type='adam'
                )
                protos.append(img)
                coeffs.append(coef)
                if verbose:
                    print(f"  Class {cls} done")
            results[f'Eig-{mode}'] = protos
            all_coefficients[f'Eig-{mode}'] = coeffs
            correct, preds = verify_prototypes(model, protos, device)
            print(f"  → Verification: {correct}/10 classified correctly | Predictions: {preds}")
        
        # Save visualizations
        visualize_eigenspace_prototypes(
            results,
            title=f'{model_name.upper()} - Eigenspace Prototype Methods',
            save_path=output_dir / f'eigenspace_{model_name}.png'
        )
        
        visualize_coefficient_distribution(
            all_coefficients,
            eigenspace,
            save_path=output_dir / f'coefficients_{model_name}.png'
        )
    
    print("\n" + "="*50)
    print("Experiment complete!")
    print(f"Outputs saved to: {output_dir}")
    print("="*50)


def main():
    """Main entry point for the eigenspace experiment."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Eigenspace Prototype Generation Experiment')
    parser.add_argument(
        '--output-dir', '-o', type=str,
        default=str(Path(__file__).parent),
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--models', '-m', type=str, nargs='+',
        default=['mlp', 'lenet', 'resnet'],
        choices=['mlp', 'lenet', 'resnet'],
        help='Models to test'
    )
    parser.add_argument(
        '--components', '-c', type=int, default=100,
        help='Number of PCA components (default: 100)'
    )
    parser.add_argument(
        '--steps', '-s', type=int, default=300,
        help='Number of optimization steps (default: 300)'
    )
    parser.add_argument(
        '--epochs', '-e', type=int, default=5,
        help='Training epochs per model (default: 5)'
    )
    parser.add_argument(
        '--quiet', '-q', action='store_true',
        help='Suppress per-class progress output'
    )
    
    args = parser.parse_args()
    
    run_eigenspace_experiment(
        output_dir=Path(args.output_dir),
        model_names=args.models,
        n_components=args.components,
        num_steps=args.steps,
        epochs=args.epochs,
        verbose=not args.quiet,
    )


if __name__ == '__main__':
    main()

