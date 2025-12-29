"""
Plasticity Collapse Experiment: Alternating training on MNIST and CIFAR-10.

This experiment investigates whether neural networks lose their ability to learn
new tasks (plasticity collapse) when trained on alternating datasets with
periodic label permutations.

Experimental Setup:
- Train a ResNet model alternating between MNIST and CIFAR-10
- Train for N epochs at a time on each dataset
- Every N*K epochs, permute the labels for both datasets
- Track performance on both datasets throughout training
- Compare SGD vs Adam optimizers

Key metrics:
- Accuracy on each dataset after each training phase
- Learning speed (how quickly accuracy improves after switching)
- Forgetting rate (how much performance drops when switching away)
- Plasticity (ability to learn new label mappings after permutation)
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
# Unified ResNet for both MNIST and CIFAR-10
# =============================================================================


class BasicBlock(nn.Module):
    """Basic residual block for ResNet."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetUnified(nn.Module):
    """
    ResNet that accepts both MNIST (1-channel, 28x28) and CIFAR-10 (3-channel, 32x32).
    
    Normalizes inputs to 3-channel 32x32 format internally.
    Uses a shared backbone with dataset-specific heads.
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        
        # Initial conv accepts 3 channels (MNIST will be expanded)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # Residual blocks
        self.layer1 = self._make_layer(16, 2, stride=1)
        self.layer2 = self._make_layer(32, 2, stride=2)
        self.layer3 = self._make_layer(64, 2, stride=2)
        
        # Single classifier head (labels are permuted, not heads switched)
        self.fc = nn.Linear(64, num_classes)
    
    def _make_layer(self, out_channels: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
    
    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input to 3-channel 32x32 format."""
        # Handle MNIST: [B, 1, 28, 28] -> [B, 3, 32, 32]
        if x.size(1) == 1:
            # Expand to 3 channels
            x = x.expand(-1, 3, -1, -1)
        
        # Resize to 32x32 if needed
        if x.size(2) != 32 or x.size(3) != 32:
            x = F.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize input format
        x = self._normalize_input(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


# =============================================================================
# Dataset with Label Permutation
# =============================================================================


class PermutedLabelDataset(Dataset):
    """Wrapper that applies label permutation to a dataset."""
    
    def __init__(self, dataset: Dataset, permutation: Optional[torch.Tensor] = None):
        self.dataset = dataset
        self.permutation = permutation  # Maps original label -> new label
    
    def set_permutation(self, permutation: Optional[torch.Tensor]):
        """Update the label permutation."""
        self.permutation = permutation
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        if self.permutation is not None:
            y = self.permutation[y].item()
        return x, y


def create_random_permutation(num_classes: int = 10, seed: Optional[int] = None) -> torch.Tensor:
    """Create a random permutation of labels."""
    if seed is not None:
        torch.manual_seed(seed)
    return torch.randperm(num_classes)


# =============================================================================
# Data Loading
# =============================================================================


def get_mnist(train: bool = True) -> Dataset:
    """Load MNIST dataset with standard normalization."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def get_cifar10(train: bool = True) -> Dataset:
    """Load CIFAR-10 dataset with standard normalization."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    return datasets.CIFAR10('./data', train=train, download=True, transform=transform)


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# =============================================================================
# Training and Evaluation
# =============================================================================


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    
    return correct / total


# =============================================================================
# Experiment Configuration
# =============================================================================


@dataclass
class ExperimentConfig:
    """Configuration for the plasticity collapse experiment."""
    
    # Training schedule
    n_epochs_per_switch: int = 5  # N: epochs on each dataset before switching
    n_switches_per_permutation: int = 4  # K: switches before permuting labels
    n_permutation_cycles: int = 3  # M: number of permutation cycles
    
    # Training hyperparameters
    batch_size: int = 128
    lr_sgd: float = 0.01
    lr_adam: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 1e-4
    
    # Model
    num_classes: int = 10
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None
    
    @property
    def total_epochs(self) -> int:
        """Total number of epochs in the experiment."""
        # Each switch trains for N epochs, we do K switches per permutation, M permutations
        # But switches alternate between datasets, so total epochs = N * K * M
        return self.n_epochs_per_switch * self.n_switches_per_permutation * self.n_permutation_cycles
    
    @property
    def epochs_per_permutation_cycle(self) -> int:
        """Epochs in one permutation cycle."""
        return self.n_epochs_per_switch * self.n_switches_per_permutation


# =============================================================================
# Results Tracking
# =============================================================================


@dataclass
class TrainingHistory:
    """Tracks training history for analysis."""
    
    # Per-epoch metrics
    epochs: list[int] = field(default_factory=list)
    dataset_trained: list[str] = field(default_factory=list)  # 'mnist' or 'cifar10'
    permutation_id: list[int] = field(default_factory=list)  # Which permutation is active
    
    # Accuracies after each epoch
    mnist_accuracy: list[float] = field(default_factory=list)
    cifar10_accuracy: list[float] = field(default_factory=list)
    
    # Training loss
    train_loss: list[float] = field(default_factory=list)
    
    def add_entry(
        self,
        epoch: int,
        dataset: str,
        perm_id: int,
        mnist_acc: float,
        cifar_acc: float,
        loss: float,
    ):
        self.epochs.append(epoch)
        self.dataset_trained.append(dataset)
        self.permutation_id.append(perm_id)
        self.mnist_accuracy.append(mnist_acc)
        self.cifar10_accuracy.append(cifar_acc)
        self.train_loss.append(loss)


# =============================================================================
# Main Experiment
# =============================================================================


def run_experiment_with_optimizer(
    optimizer_name: str,
    config: ExperimentConfig,
    device: torch.device,
    verbose: bool = True,
    wandb_run: Optional["wandb.sdk.wandb_run.Run"] = None,
) -> TrainingHistory:
    """
    Run the plasticity collapse experiment with a specific optimizer.
    
    Args:
        optimizer_name: 'sgd' or 'adam'
        config: Experiment configuration
        device: Torch device
        verbose: Print progress
        wandb_run: Optional wandb run for logging
    
    Returns:
        Training history
    """
    print(f"\n{'='*60}")
    print(f"Running experiment with {optimizer_name.upper()}")
    print(f"{'='*60}")
    
    # Initialize model
    model = ResNetUnified(num_classes=config.num_classes).to(device)
    
    # Create optimizer
    if optimizer_name == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.lr_sgd,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.lr_adam,
            weight_decay=config.weight_decay,
        )
    
    # Load datasets
    mnist_train_raw = get_mnist(train=True)
    mnist_test_raw = get_mnist(train=False)
    cifar_train_raw = get_cifar10(train=True)
    cifar_test_raw = get_cifar10(train=False)
    
    # Wrap with permutation capability
    mnist_train = PermutedLabelDataset(mnist_train_raw)
    mnist_test = PermutedLabelDataset(mnist_test_raw)
    cifar_train = PermutedLabelDataset(cifar_train_raw)
    cifar_test = PermutedLabelDataset(cifar_test_raw)
    
    # Create dataloaders
    mnist_train_loader = DataLoader(mnist_train, batch_size=config.batch_size, shuffle=True)
    mnist_test_loader = DataLoader(mnist_test, batch_size=config.batch_size, shuffle=False)
    cifar_train_loader = DataLoader(cifar_train, batch_size=config.batch_size, shuffle=True)
    cifar_test_loader = DataLoader(cifar_test, batch_size=config.batch_size, shuffle=False)
    
    # Initialize history
    history = TrainingHistory()
    
    # Initialize permutations (identity for first cycle)
    current_perm_id = 0
    mnist_perm = None  # Identity
    cifar_perm = None  # Identity
    
    # Track global epoch
    global_epoch = 0
    
    # Evaluate epoch 0 (before any training) to get baseline
    mnist_acc_0 = evaluate(model, mnist_test_loader, device)
    cifar_acc_0 = evaluate(model, cifar_test_loader, device)
    history.add_entry(
        epoch=0,
        dataset='none',  # No training yet
        perm_id=current_perm_id,
        mnist_acc=mnist_acc_0,
        cifar_acc=cifar_acc_0,
        loss=float('nan'),  # No training loss yet
    )
    if wandb_run is not None:
        wandb_run.log({
            f"{optimizer_name}/epoch": 0,
            f"{optimizer_name}/mnist_accuracy": mnist_acc_0,
            f"{optimizer_name}/cifar10_accuracy": cifar_acc_0,
            f"{optimizer_name}/permutation_id": current_perm_id,
        })
    if verbose:
        print(f"Epoch 0 (init): MNIST={mnist_acc_0*100:.1f}%, CIFAR={cifar_acc_0*100:.1f}%")
    
    for perm_cycle in range(config.n_permutation_cycles):
        if verbose:
            print(f"\n--- Permutation Cycle {perm_cycle + 1}/{config.n_permutation_cycles} ---")
        
        # Update permutations at the start of each cycle (except first)
        if perm_cycle > 0:
            current_perm_id = perm_cycle
            mnist_perm = create_random_permutation(config.num_classes, seed=perm_cycle * 100)
            cifar_perm = create_random_permutation(config.num_classes, seed=perm_cycle * 100 + 1)
            
            mnist_train.set_permutation(mnist_perm)
            mnist_test.set_permutation(mnist_perm)
            cifar_train.set_permutation(cifar_perm)
            cifar_test.set_permutation(cifar_perm)
            
            if verbose:
                print(f"  New MNIST permutation: {mnist_perm.tolist()}")
                print(f"  New CIFAR permutation: {cifar_perm.tolist()}")
        
        # Alternating training within this permutation cycle
        for switch in range(config.n_switches_per_permutation):
            # Determine which dataset to train on
            # Alternate: MNIST, CIFAR, MNIST, CIFAR, ...
            is_mnist = (switch % 2 == 0)
            dataset_name = 'mnist' if is_mnist else 'cifar10'
            train_loader = mnist_train_loader if is_mnist else cifar_train_loader
            
            if verbose:
                print(f"\n  Switch {switch + 1}/{config.n_switches_per_permutation}: Training on {dataset_name.upper()}")
            
            # Train for N epochs
            for _ in range(config.n_epochs_per_switch):
                global_epoch += 1
                
                # Train
                loss = train_epoch(model, train_loader, optimizer, device)
                
                # Evaluate on both datasets
                mnist_acc = evaluate(model, mnist_test_loader, device)
                cifar_acc = evaluate(model, cifar_test_loader, device)
                
                # Record history
                history.add_entry(
                    epoch=global_epoch,
                    dataset=dataset_name,
                    perm_id=current_perm_id,
                    mnist_acc=mnist_acc,
                    cifar_acc=cifar_acc,
                    loss=loss,
                )
                
                # Log to wandb
                if wandb_run is not None:
                    wandb_run.log({
                        f"{optimizer_name}/epoch": global_epoch,
                        f"{optimizer_name}/train_loss": loss,
                        f"{optimizer_name}/mnist_accuracy": mnist_acc,
                        f"{optimizer_name}/cifar10_accuracy": cifar_acc,
                        f"{optimizer_name}/dataset_trained": 0 if is_mnist else 1,
                        f"{optimizer_name}/permutation_id": current_perm_id,
                    })
                
                if verbose:
                    print(f"    Epoch {global_epoch}: loss={loss:.4f}, "
                          f"MNIST={mnist_acc*100:.1f}%, CIFAR={cifar_acc*100:.1f}%")
    
    return history


def visualize_results(
    histories: dict[str, TrainingHistory],
    config: ExperimentConfig,
    save_path: Optional[Path] = None,
):
    """
    Visualize the plasticity collapse experiment results.
    
    Args:
        histories: Dict mapping optimizer name to training history
        config: Experiment configuration
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Plasticity Collapse Experiment: MNIST ↔ CIFAR-10 Alternating Training',
                 fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c'}
    
    # Calculate epochs where permutations occur
    perm_epochs = [
        config.epochs_per_permutation_cycle * (i + 1)
        for i in range(config.n_permutation_cycles - 1)
    ]
    
    # Calculate epochs where dataset switches occur
    switch_epochs = []
    for perm in range(config.n_permutation_cycles):
        base = perm * config.epochs_per_permutation_cycle
        for switch in range(1, config.n_switches_per_permutation):
            switch_epochs.append(base + switch * config.n_epochs_per_switch)
    
    for opt_name, history in histories.items():
        color = colors[opt_name]
        epochs = np.array(history.epochs)
        
        # Top left: MNIST accuracy
        ax = axes[0, 0]
        ax.plot(epochs, np.array(history.mnist_accuracy) * 100,
                color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        
        # Top right: CIFAR-10 accuracy
        ax = axes[0, 1]
        ax.plot(epochs, np.array(history.cifar10_accuracy) * 100,
                color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        
        # Bottom left: Training loss
        ax = axes[1, 0]
        ax.plot(epochs, history.train_loss,
                color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        
        # Bottom right: Combined view with dataset indicators
        ax = axes[1, 1]
        ax.plot(epochs, np.array(history.mnist_accuracy) * 100,
                color=color, linestyle='-', label=f'{opt_name.upper()} MNIST',
                linewidth=2, alpha=0.8)
        ax.plot(epochs, np.array(history.cifar10_accuracy) * 100,
                color=color, linestyle='--', label=f'{opt_name.upper()} CIFAR',
                linewidth=2, alpha=0.7)
    
    # Add vertical lines for permutations and switches
    for ax in axes.flat:
        # Permutation changes (dashed red)
        for pe in perm_epochs:
            ax.axvline(x=pe, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
        
        # Dataset switches (dotted gray)
        for se in switch_epochs:
            ax.axvline(x=se, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    
    # Configure individual axes
    axes[0, 0].set_title('MNIST Accuracy Over Time')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('CIFAR-10 Accuracy Over Time')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Training Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend(loc='upper right')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Combined: Both Datasets')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend(loc='lower right', fontsize=8, ncol=2)
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add annotations
    fig.text(0.5, 0.02,
             f'N={config.n_epochs_per_switch} epochs/switch, '
             f'K={config.n_switches_per_permutation} switches/permutation, '
             f'M={config.n_permutation_cycles} permutation cycles | '
             f'Red dashed: label permutation | Gray dotted: dataset switch',
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def visualize_plasticity_analysis(
    histories: dict[str, TrainingHistory],
    config: ExperimentConfig,
    save_path: Optional[Path] = None,
):
    """
    Analyze and visualize plasticity metrics.
    
    Metrics:
    1. Recovery rate: How quickly accuracy recovers after switching datasets
    2. Forgetting rate: How much accuracy drops when not training on a dataset
    3. Adaptation to new permutations: How well the model learns after label shuffle
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Plasticity Analysis', fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c'}
    
    for opt_name, history in histories.items():
        color = colors[opt_name]
        epochs = np.array(history.epochs)
        mnist_acc = np.array(history.mnist_accuracy)
        cifar_acc = np.array(history.cifar10_accuracy)
        datasets_arr = np.array(history.dataset_trained)
        perm_ids = np.array(history.permutation_id)
        
        # Compute per-switch metrics
        n_epochs = config.n_epochs_per_switch
        switch_starts = []
        switch_ends = []
        switch_datasets = []
        switch_perms = []
        
        for i in range(0, len(epochs), n_epochs):
            if i + n_epochs <= len(epochs):
                switch_starts.append(i)
                switch_ends.append(i + n_epochs - 1)
                switch_datasets.append(datasets_arr[i])
                switch_perms.append(perm_ids[i])
        
        # 1. Recovery rate: accuracy gain during each training phase
        recovery_mnist = []
        recovery_cifar = []
        switch_indices = []
        
        for i, (start, end, ds) in enumerate(zip(switch_starts, switch_ends, switch_datasets)):
            # Accuracy at start vs end of this switch
            acc_start_m = mnist_acc[start]
            acc_end_m = mnist_acc[end]
            acc_start_c = cifar_acc[start]
            acc_end_c = cifar_acc[end]
            
            if ds == 'mnist':
                recovery_mnist.append(acc_end_m - acc_start_m)
                recovery_cifar.append(acc_end_c - acc_start_c)  # Should be negative (forgetting)
            else:
                recovery_mnist.append(acc_end_m - acc_start_m)  # Should be negative
                recovery_cifar.append(acc_end_c - acc_start_c)
            
            switch_indices.append(i)
        
        # Plot recovery rates
        ax = axes[0]
        x = np.array(switch_indices)
        ax.plot(x, np.array(recovery_mnist) * 100, color=color, linestyle='-',
                label=f'{opt_name.upper()} MNIST', marker='o', markersize=4)
        ax.plot(x, np.array(recovery_cifar) * 100, color=color, linestyle='--',
                label=f'{opt_name.upper()} CIFAR', marker='s', markersize=4)
        
        # 2. Accuracy at end of each switch for the trained dataset
        trained_acc = []
        for start, end, ds in zip(switch_starts, switch_ends, switch_datasets):
            if ds == 'mnist':
                trained_acc.append(mnist_acc[end])
            else:
                trained_acc.append(cifar_acc[end])
        
        ax = axes[1]
        ax.plot(switch_indices, np.array(trained_acc) * 100, color=color,
                label=opt_name.upper(), marker='o', markersize=4)
        
        # 3. Performance after each permutation change
        # Group by permutation ID
        perm_final_accs = {}
        for perm_id in np.unique(perm_ids):
            mask = perm_ids == perm_id
            perm_final_accs[perm_id] = {
                'mnist': mnist_acc[mask][-1] if mask.sum() > 0 else 0,
                'cifar': cifar_acc[mask][-1] if mask.sum() > 0 else 0,
            }
        
        ax = axes[2]
        perm_x = list(perm_final_accs.keys())
        mnist_finals = [perm_final_accs[p]['mnist'] * 100 for p in perm_x]
        cifar_finals = [perm_final_accs[p]['cifar'] * 100 for p in perm_x]
        
        width = 0.15
        offset = 0.08 if opt_name == 'sgd' else -0.08
        ax.bar(np.array(perm_x) + offset - width/2, mnist_finals, width,
               label=f'{opt_name.upper()} MNIST', color=color, alpha=0.7)
        ax.bar(np.array(perm_x) + offset + width/2, cifar_finals, width,
               label=f'{opt_name.upper()} CIFAR', color=color, alpha=0.4, hatch='//')
    
    # Configure axes
    axes[0].set_title('Accuracy Change per Training Phase')
    axes[0].set_xlabel('Switch Index')
    axes[0].set_ylabel('Accuracy Change (%)')
    axes[0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Peak Accuracy of Trained Dataset')
    axes[1].set_xlabel('Switch Index')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_title('Final Accuracy per Permutation Cycle')
    axes[2].set_xlabel('Permutation Cycle')
    axes[2].set_ylabel('Final Accuracy (%)')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def run_full_experiment(
    config: Optional[ExperimentConfig] = None,
    verbose: bool = True,
):
    """
    Run the complete plasticity collapse experiment.
    
    Args:
        config: Experiment configuration (uses defaults if None)
        verbose: Print progress
    """
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    print(f"Total epochs: {config.total_epochs}")
    print(f"Schedule: N={config.n_epochs_per_switch} epochs/switch, "
          f"K={config.n_switches_per_permutation} switches/permutation, "
          f"M={config.n_permutation_cycles} permutation cycles")
    
    # Initialize wandb if enabled
    wandb_run = None
    if config.use_wandb:
        if not WANDB_AVAILABLE:
            print("Warning: wandb not installed. Install with 'pip install wandb' to enable logging.")
        else:
            wandb_run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                config={
                    "n_epochs_per_switch": config.n_epochs_per_switch,
                    "n_switches_per_permutation": config.n_switches_per_permutation,
                    "n_permutation_cycles": config.n_permutation_cycles,
                    "total_epochs": config.total_epochs,
                    "batch_size": config.batch_size,
                    "lr_sgd": config.lr_sgd,
                    "lr_adam": config.lr_adam,
                    "momentum": config.momentum,
                    "weight_decay": config.weight_decay,
                    "num_classes": config.num_classes,
                },
            )
            print(f"Wandb run initialized: {wandb_run.url}")
    
    # Run with both optimizers
    histories = {}
    
    for opt_name in ['sgd', 'adam']:
        history = run_experiment_with_optimizer(
            opt_name, config, device, verbose=verbose, wandb_run=wandb_run
        )
        histories[opt_name] = history
    
    # Visualize results
    print("\n" + "="*60)
    print("Creating visualizations...")
    
    results_path = config.output_dir / 'plasticity_collapse_results.png'
    analysis_path = config.output_dir / 'plasticity_analysis.png'
    
    visualize_results(
        histories, config,
        save_path=results_path
    )
    
    visualize_plasticity_analysis(
        histories, config,
        save_path=analysis_path
    )
    
    # Log images to wandb
    if wandb_run is not None:
        wandb_run.log({
            "results_plot": wandb.Image(str(results_path)),
            "analysis_plot": wandb.Image(str(analysis_path)),
        })
        wandb_run.finish()
        print("Wandb run finished and images logged.")
    
    print("\n" + "="*60)
    print("Experiment complete!")
    print(f"Outputs saved to: {config.output_dir}")
    print("="*60)
    
    return histories


def main():
    """Main entry point for the plasticity collapse experiment."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Plasticity Collapse Experiment: MNIST ↔ CIFAR-10'
    )
    parser.add_argument(
        '-n', '--epochs-per-switch', type=int, default=5,
        help='N: Number of epochs training on each dataset before switching (default: 5)'
    )
    parser.add_argument(
        '-k', '--switches-per-permutation', type=int, default=4,
        help='K: Number of dataset switches before permuting labels (default: 4)'
    )
    parser.add_argument(
        '-m', '--permutation-cycles', type=int, default=3,
        help='M: Number of permutation cycles (default: 3)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=128,
        help='Batch size (default: 128)'
    )
    parser.add_argument(
        '--lr-sgd', type=float, default=0.01,
        help='Learning rate for SGD (default: 0.01)'
    )
    parser.add_argument(
        '--lr-adam', type=float, default=0.001,
        help='Learning rate for Adam (default: 0.001)'
    )
    parser.add_argument(
        '-o', '--output-dir', type=str, default=str(Path(__file__).parent),
        help='Output directory (default: same as script)'
    )
    parser.add_argument(
        '-q', '--quiet', action='store_true',
        help='Suppress per-epoch output'
    )
    parser.add_argument(
        '--no-wandb', action='store_true',
        help='Disable wandb logging'
    )
    parser.add_argument(
        '--wandb-project', type=str, default='plasticity-collapse',
        help='Wandb project name (default: plasticity-collapse)'
    )
    parser.add_argument(
        '--wandb-entity', type=str, default=None,
        help='Wandb entity/team name (default: None, uses default entity)'
    )
    
    args = parser.parse_args()
    
    config = ExperimentConfig(
        n_epochs_per_switch=args.epochs_per_switch,
        n_switches_per_permutation=args.switches_per_permutation,
        n_permutation_cycles=args.permutation_cycles,
        batch_size=args.batch_size,
        lr_sgd=args.lr_sgd,
        lr_adam=args.lr_adam,
        output_dir=Path(args.output_dir),
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    
    run_full_experiment(config, verbose=not args.quiet)


if __name__ == '__main__':
    main()

