"""
Plasticity Collapse Experiment V2: CIFAR-10 Speedrun Architecture.

This version uses the actual architecture patterns from CIFAR-10 speedruns:
- Whitening layer (data-dependent initialization)
- SiLU activation
- ConvBN blocks with specific channel progression
- Global max pooling
- Muon optimizer with Newton-Schulz orthogonalization
- FP16 training on CUDA
- torch.compile for speed

Experimental Setup:
- Train alternating between MNIST and CIFAR-10
- Train for N epochs at a time on each dataset
- Every N*K epochs, permute the labels for both datasets
- Track performance on both datasets throughout training
- Compare SGD, Adam, and Muon optimizers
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
from torch import Tensor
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
# Muon Optimizer (from CIFAR-10 Speedrun)
# =============================================================================


def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5) -> Tensor:
    """
    Newton-Schulz iteration to compute G @ (G.T @ G)^(-1/2).
    
    This orthogonalizes the gradient matrix, making updates more isotropic.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    
    original_shape = G.shape
    G = G.reshape(G.shape[0], -1)
    
    # Transpose if needed to make it "tall"
    transposed = False
    if G.shape[0] < G.shape[1]:
        G = G.T
        transposed = True
    
    # Normalize
    G = G / (G.norm() + 1e-7)
    
    # Newton-Schulz iterations
    for _ in range(steps):
        A = G @ G.T
        B = b * A + c * A @ A
        G = a * G + B @ G
    
    if transposed:
        G = G.T
    
    return G.reshape(original_shape)


class Muon(optim.Optimizer):
    """
    Muon optimizer with Newton-Schulz orthogonalization for conv layers.
    """
    
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            weight_decay = group['weight_decay']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                g = p.grad
                
                if weight_decay != 0:
                    g = g.add(p, alpha=weight_decay)
                
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                
                if nesterov:
                    g = g.add(buf, alpha=momentum)
                else:
                    g = buf
                
                # Apply Newton-Schulz for conv layers (4D tensors)
                if p.ndim == 4 and p.shape[0] >= 4 and p.shape[1] >= 4:
                    g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                
                p.add_(g, alpha=-lr)


# =============================================================================
# Speedrun Architecture Components
# =============================================================================


class Whitening(nn.Module):
    """
    Whitening layer that decorrelates input features.
    
    Initialized from data using eigendecomposition of covariance matrix.
    For MNIST, we expand to 3 channels first.
    """
    
    def __init__(self, num_features: int = 3, kernel_size: int = 2):
        super().__init__()
        self.kernel_size = kernel_size
        # Output channels = input_channels * kernel_size^2 (patch-based)
        out_features = num_features * kernel_size * kernel_size
        self.conv = nn.Conv2d(
            num_features, out_features, kernel_size,
            stride=kernel_size, padding=0, bias=True
        )
        # Initialize to identity-like transform
        nn.init.eye_(self.conv.weight.view(out_features, -1))
        nn.init.zeros_(self.conv.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)
    
    @torch.no_grad()
    def init_from_data(self, images: Tensor):
        """Initialize whitening from a batch of images using eigendecomposition."""
        B, C, H, W = images.shape
        k = self.kernel_size
        original_device = images.device
        
        # Move to CPU for eigendecomposition (not supported on MPS)
        images_cpu = images.cpu()
        
        # Extract patches
        patches = F.unfold(images_cpu, kernel_size=k, stride=k)  # [B, C*k*k, num_patches]
        patches = patches.transpose(1, 2).reshape(-1, C * k * k)  # [B*num_patches, C*k*k]
        
        # Compute mean and covariance
        mean = patches.mean(dim=0)
        centered = patches - mean
        cov = (centered.T @ centered) / (patches.shape[0] - 1)
        
        # Eigendecomposition (on CPU)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov + 1e-5 * torch.eye(cov.shape[0]))
        
        # Whitening transform: W = V @ diag(1/sqrt(eigenvalues)) @ V.T
        D_inv_sqrt = torch.diag(1.0 / torch.sqrt(eigenvalues + 1e-5))
        W = eigenvectors @ D_inv_sqrt @ eigenvectors.T
        
        # Set conv weights (move back to original device)
        self.conv.weight.copy_(W.view(C * k * k, C, k, k).to(original_device))
        self.conv.bias.copy_((-mean @ W.T).to(original_device))


class ConvBN(nn.Module):
    """Conv + BatchNorm + SiLU activation."""
    
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
    
    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.bn(self.conv(x)))


class ConvBlock(nn.Module):
    """Residual-style block with two convs."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: Tensor) -> Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + x)


class SpeedrunNet(nn.Module):
    """
    CIFAR-10 Speedrun-style architecture.
    
    Architecture:
    - Whitening layer (2x2 patches -> 12 channels)
    - Conv blocks: 12 -> 64 -> 128 -> 256 -> 256
    - MaxPool after some layers
    - Global max pooling
    - Linear head
    
    Designed for CIFAR-10 (32x32x3) but handles MNIST (28x28x1) by
    expanding channels and resizing.
    """
    
    def __init__(self, num_classes: int = 10, use_whitening: bool = True):
        super().__init__()
        self.use_whitening = use_whitening
        
        # Whitening: 3 channels, 2x2 patches -> 12 channels, 16x16 spatial
        if use_whitening:
            self.whiten = Whitening(num_features=3, kernel_size=2)
            in_ch = 12
        else:
            self.whiten = None
            in_ch = 3
        
        # Main network (channels inspired by speedrun)
        self.conv1 = ConvBN(in_ch, 64, 3, 1, 1)
        self.block1 = ConvBlock(64)
        
        self.conv2 = ConvBN(64, 128, 3, 1, 1)
        self.pool1 = nn.MaxPool2d(2)  # 16x16 -> 8x8 (or 14x14 -> 7x7)
        self.block2 = ConvBlock(128)
        
        self.conv3 = ConvBN(128, 256, 3, 1, 1)
        self.pool2 = nn.MaxPool2d(2)  # 8x8 -> 4x4
        self.block3 = ConvBlock(256)
        
        self.conv4 = ConvBN(256, 256, 3, 1, 1)
        self.block4 = ConvBlock(256)
        
        # Head
        self.head = nn.Linear(256, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def _normalize_input(self, x: Tensor) -> Tensor:
        """Convert input to 3-channel 32x32."""
        # MNIST: [B, 1, 28, 28] -> [B, 3, 32, 32]
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        if x.size(2) != 32 or x.size(3) != 32:
            x = F.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
        return x
    
    def forward(self, x: Tensor) -> Tensor:
        x = self._normalize_input(x)
        
        if self.whiten is not None:
            x = self.whiten(x)  # [B, 12, 16, 16]
        
        x = self.conv1(x)
        x = self.block1(x)
        
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.block2(x)
        
        x = self.conv3(x)
        x = self.pool2(x)
        x = self.block3(x)
        
        x = self.conv4(x)
        x = self.block4(x)
        
        # Global max pooling (speedrun style)
        x = F.adaptive_max_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.head(x)
        return x
    
    def init_whitening(self, dataloader: DataLoader, device: torch.device):
        """Initialize whitening layer from training data."""
        if self.whiten is None:
            return
        
        # Collect a batch of images
        images_list = []
        for x, _ in dataloader:
            x = self._normalize_input(x.to(device))
            images_list.append(x)
            if len(images_list) * x.size(0) >= 5000:
                break
        
        images = torch.cat(images_list, dim=0)[:5000]
        self.whiten.init_from_data(images)
        print(f"Whitening initialized from {images.shape[0]} images")


# =============================================================================
# Dataset with Augmentation and Label Permutation
# =============================================================================


class AugmentedDataset(Dataset):
    """Dataset wrapper with augmentation and label permutation."""
    
    def __init__(
        self,
        dataset: Dataset,
        augment: bool = False,
        is_cifar: bool = False,
        permutation: Optional[Tensor] = None,
    ):
        self.dataset = dataset
        self.augment = augment
        self.is_cifar = is_cifar
        self.permutation = permutation
    
    def set_permutation(self, permutation: Optional[Tensor]):
        self.permutation = permutation
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        
        # Apply augmentation for CIFAR training
        if self.augment and self.is_cifar:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[2])
            
            # Random crop with padding
            pad = 4
            x = F.pad(x, [pad, pad, pad, pad], mode='reflect')
            i = torch.randint(0, 2 * pad, (1,)).item()
            j = torch.randint(0, 2 * pad, (1,)).item()
            x = x[:, i:i+32, j:j+32]
        
        if self.permutation is not None:
            y = self.permutation[y].item()
        
        return x, y


def create_random_permutation(num_classes: int = 10, seed: Optional[int] = None) -> Tensor:
    """Create a random permutation of labels."""
    if seed is not None:
        torch.manual_seed(seed)
    return torch.randperm(num_classes)


# =============================================================================
# Data Loading
# =============================================================================


def get_mnist(train: bool = True) -> Dataset:
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def get_cifar10(train: bool = True) -> Dataset:
    """Load CIFAR-10 dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    return datasets.CIFAR10('./data', train=train, download=True, transform=transform)


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


# =============================================================================
# Experiment Configuration
# =============================================================================


@dataclass
class ExperimentConfigV2:
    """Configuration for the plasticity collapse experiment v2."""
    
    # Training schedule
    n_epochs_per_switch: int = 5
    n_switches_per_permutation: int = 4
    n_permutation_cycles: int = 3
    
    # Training hyperparameters
    batch_size: int = 512
    lr_sgd: float = 0.1
    lr_adam: float = 0.001
    lr_muon: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 1e-4
    
    # Model
    num_classes: int = 10
    use_whitening: bool = True
    
    # Optimizers to test
    optimizers: tuple[str, ...] = ('sgd', 'adam', 'muon')
    
    # Augmentation and compilation
    use_augmentation: bool = True
    use_compile: bool = True
    use_amp: bool = True  # Automatic mixed precision
    
    # Training order
    start_with_cifar: bool = False  # If True, start with CIFAR-10 instead of MNIST
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None
    
    @property
    def total_epochs(self) -> int:
        return self.n_epochs_per_switch * self.n_switches_per_permutation * self.n_permutation_cycles
    
    @property
    def epochs_per_permutation_cycle(self) -> int:
        return self.n_epochs_per_switch * self.n_switches_per_permutation


# =============================================================================
# Results Tracking
# =============================================================================


@dataclass
class TrainingHistoryV2:
    """Tracks training history for analysis."""
    
    epochs: list[int] = field(default_factory=list)
    dataset_trained: list[str] = field(default_factory=list)
    permutation_id: list[int] = field(default_factory=list)
    mnist_accuracy: list[float] = field(default_factory=list)
    cifar10_accuracy: list[float] = field(default_factory=list)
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
# Training and Evaluation
# =============================================================================


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Train for one epoch with optional AMP."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    use_amp = scaler is not None and device.type == 'cuda'
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        if use_amp:
            with torch.amp.autocast('cuda'):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    
    return correct / total


# =============================================================================
# Main Experiment
# =============================================================================


def create_optimizer(
    name: str,
    model: nn.Module,
    config: ExperimentConfigV2,
) -> optim.Optimizer:
    """Create optimizer by name."""
    if name == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=config.lr_sgd,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    elif name == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=config.lr_adam,
            weight_decay=config.weight_decay,
        )
    elif name == 'muon':
        return Muon(
            model.parameters(),
            lr=config.lr_muon,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def run_experiment_with_optimizer(
    optimizer_name: str,
    config: ExperimentConfigV2,
    device: torch.device,
    verbose: bool = True,
    wandb_run: Optional["wandb.sdk.wandb_run.Run"] = None,
) -> TrainingHistoryV2:
    """Run the experiment with a specific optimizer."""
    print(f"\n{'='*60}")
    print(f"Running experiment with {optimizer_name.upper()}")
    print(f"{'='*60}")
    
    # Initialize model
    model = SpeedrunNet(
        num_classes=config.num_classes,
        use_whitening=config.use_whitening,
    ).to(device)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Use channels_last for CUDA
    if device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
    
    # Compile model if enabled
    compiled = False
    if config.use_compile and hasattr(torch, 'compile'):
        try:
            model = torch.compile(model, mode='reduce-overhead')
            compiled = True
            print("Model compiled with torch.compile")
        except Exception as e:
            print(f"torch.compile not available: {e}")
    
    # Create optimizer
    optimizer = create_optimizer(optimizer_name, model, config)
    
    # AMP scaler for CUDA
    scaler = None
    if config.use_amp and device.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda')
        print("Using AMP (FP16)")
    
    # Load datasets
    mnist_train_raw = get_mnist(train=True)
    mnist_test_raw = get_mnist(train=False)
    cifar_train_raw = get_cifar10(train=True)
    cifar_test_raw = get_cifar10(train=False)
    
    # Wrap with augmentation and permutation
    mnist_train = AugmentedDataset(mnist_train_raw, augment=False, is_cifar=False)
    mnist_test = AugmentedDataset(mnist_test_raw, augment=False, is_cifar=False)
    cifar_train = AugmentedDataset(cifar_train_raw, augment=config.use_augmentation, is_cifar=True)
    cifar_test = AugmentedDataset(cifar_test_raw, augment=False, is_cifar=True)
    
    # Create dataloaders
    num_workers = 4 if device.type == 'cuda' else 0
    pin_memory = device.type == 'cuda'
    
    mnist_train_loader = DataLoader(
        mnist_train, batch_size=config.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    mnist_test_loader = DataLoader(
        mnist_test, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    cifar_train_loader = DataLoader(
        cifar_train, batch_size=config.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    cifar_test_loader = DataLoader(
        cifar_test, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    # Initialize whitening from CIFAR-10 data (it's the harder task)
    if config.use_whitening and not compiled:
        model.init_whitening(cifar_train_loader, device)
    
    # Initialize history
    history = TrainingHistoryV2()
    
    # Initialize permutations
    current_perm_id = 0
    mnist_perm = None
    cifar_perm = None
    
    global_epoch = 0
    
    # Evaluate epoch 0
    mnist_acc_0 = evaluate(model, mnist_test_loader, device)
    cifar_acc_0 = evaluate(model, cifar_test_loader, device)
    history.add_entry(
        epoch=0, dataset='none', perm_id=current_perm_id,
        mnist_acc=mnist_acc_0, cifar_acc=cifar_acc_0, loss=float('nan'),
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
        
        for switch in range(config.n_switches_per_permutation):
            # Determine which dataset to train on based on start_with_cifar flag
            if config.start_with_cifar:
                is_mnist = (switch % 2 == 1)  # Start with CIFAR (switch 0 = CIFAR)
            else:
                is_mnist = (switch % 2 == 0)  # Start with MNIST (switch 0 = MNIST)
            dataset_name = 'mnist' if is_mnist else 'cifar10'
            train_loader = mnist_train_loader if is_mnist else cifar_train_loader
            
            if verbose:
                print(f"\n  Switch {switch + 1}/{config.n_switches_per_permutation}: "
                      f"Training on {dataset_name.upper()}")
            
            for _ in range(config.n_epochs_per_switch):
                global_epoch += 1
                
                loss = train_epoch(model, train_loader, optimizer, device, scaler)
                mnist_acc = evaluate(model, mnist_test_loader, device)
                cifar_acc = evaluate(model, cifar_test_loader, device)
                
                history.add_entry(
                    epoch=global_epoch, dataset=dataset_name, perm_id=current_perm_id,
                    mnist_acc=mnist_acc, cifar_acc=cifar_acc, loss=loss,
                )
                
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


# =============================================================================
# Visualization
# =============================================================================


def visualize_results(
    histories: dict[str, TrainingHistoryV2],
    config: ExperimentConfigV2,
    save_path: Optional[Path] = None,
):
    """Visualize the experiment results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Plasticity Collapse V2: Speedrun Architecture',
                 fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c', 'muon': '#3498db'}
    
    perm_epochs = [
        config.epochs_per_permutation_cycle * (i + 1)
        for i in range(config.n_permutation_cycles - 1)
    ]
    
    switch_epochs = []
    for perm in range(config.n_permutation_cycles):
        base = perm * config.epochs_per_permutation_cycle
        for switch in range(1, config.n_switches_per_permutation):
            switch_epochs.append(base + switch * config.n_epochs_per_switch)
    
    for opt_name, history in histories.items():
        color = colors.get(opt_name, '#9b59b6')
        epochs = np.array(history.epochs)
        
        axes[0, 0].plot(epochs, np.array(history.mnist_accuracy) * 100,
                        color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        axes[0, 1].plot(epochs, np.array(history.cifar10_accuracy) * 100,
                        color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        
        valid_mask = ~np.isnan(history.train_loss)
        if valid_mask.any():
            axes[1, 0].plot(epochs[valid_mask], np.array(history.train_loss)[valid_mask],
                            color=color, label=opt_name.upper(), linewidth=2, alpha=0.8)
        
        axes[1, 1].plot(epochs, np.array(history.mnist_accuracy) * 100,
                        color=color, linestyle='-', label=f'{opt_name.upper()} MNIST',
                        linewidth=2, alpha=0.8)
        axes[1, 1].plot(epochs, np.array(history.cifar10_accuracy) * 100,
                        color=color, linestyle='--', label=f'{opt_name.upper()} CIFAR',
                        linewidth=2, alpha=0.7)
    
    for ax in axes.flat:
        for pe in perm_epochs:
            ax.axvline(x=pe, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
        for se in switch_epochs:
            ax.axvline(x=se, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    
    axes[0, 0].set_title('MNIST Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('CIFAR-10 Accuracy')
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
    
    axes[1, 1].set_title('Combined View')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend(loc='lower right', fontsize=8, ncol=2)
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].grid(True, alpha=0.3)
    
    fig.text(0.5, 0.02,
             f'N={config.n_epochs_per_switch}, K={config.n_switches_per_permutation}, '
             f'M={config.n_permutation_cycles} | Whitening={config.use_whitening} | '
             f'Aug={config.use_augmentation}',
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def visualize_plasticity_analysis(
    histories: dict[str, TrainingHistoryV2],
    config: ExperimentConfigV2,
    save_path: Optional[Path] = None,
):
    """Analyze and visualize plasticity metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Plasticity Analysis V2', fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c', 'muon': '#3498db'}
    
    for opt_name, history in histories.items():
        color = colors.get(opt_name, '#9b59b6')
        epochs = np.array(history.epochs)
        mnist_acc = np.array(history.mnist_accuracy)
        cifar_acc = np.array(history.cifar10_accuracy)
        datasets_arr = np.array(history.dataset_trained)
        perm_ids = np.array(history.permutation_id)
        
        n_epochs = config.n_epochs_per_switch
        switch_starts = []
        switch_ends = []
        switch_datasets = []
        
        for i in range(0, len(epochs), n_epochs):
            if i + n_epochs <= len(epochs):
                switch_starts.append(i)
                switch_ends.append(i + n_epochs - 1)
                switch_datasets.append(datasets_arr[i])
        
        recovery_mnist = []
        recovery_cifar = []
        switch_indices = []
        
        for i, (start, end, ds) in enumerate(zip(switch_starts, switch_ends, switch_datasets)):
            recovery_mnist.append(mnist_acc[end] - mnist_acc[start])
            recovery_cifar.append(cifar_acc[end] - cifar_acc[start])
            switch_indices.append(i)
        
        axes[0].plot(switch_indices, np.array(recovery_mnist) * 100, color=color, linestyle='-',
                     label=f'{opt_name.upper()} MNIST', marker='o', markersize=4)
        axes[0].plot(switch_indices, np.array(recovery_cifar) * 100, color=color, linestyle='--',
                     label=f'{opt_name.upper()} CIFAR', marker='s', markersize=4)
        
        trained_acc = []
        for start, end, ds in zip(switch_starts, switch_ends, switch_datasets):
            if ds == 'mnist':
                trained_acc.append(mnist_acc[end])
            else:
                trained_acc.append(cifar_acc[end])
        
        axes[1].plot(switch_indices, np.array(trained_acc) * 100, color=color,
                     label=opt_name.upper(), marker='o', markersize=4)
        
        perm_final_accs = {}
        for perm_id in np.unique(perm_ids):
            mask = perm_ids == perm_id
            perm_final_accs[perm_id] = {
                'mnist': mnist_acc[mask][-1] if mask.sum() > 0 else 0,
                'cifar': cifar_acc[mask][-1] if mask.sum() > 0 else 0,
            }
        
        perm_x = list(perm_final_accs.keys())
        mnist_finals = [perm_final_accs[p]['mnist'] * 100 for p in perm_x]
        cifar_finals = [perm_final_accs[p]['cifar'] * 100 for p in perm_x]
        
        n_opts = len(histories)
        opt_idx = list(histories.keys()).index(opt_name)
        width = 0.8 / (n_opts * 2)
        offset = (opt_idx - n_opts / 2 + 0.5) * width * 2
        
        axes[2].bar(np.array(perm_x) + offset - width/2, mnist_finals, width,
                    label=f'{opt_name.upper()} MNIST', color=color, alpha=0.7)
        axes[2].bar(np.array(perm_x) + offset + width/2, cifar_finals, width,
                    label=f'{opt_name.upper()} CIFAR', color=color, alpha=0.4, hatch='//')
    
    axes[0].set_title('Accuracy Change per Phase')
    axes[0].set_xlabel('Switch Index')
    axes[0].set_ylabel('Accuracy Change (%)')
    axes[0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Peak Accuracy (Trained Dataset)')
    axes[1].set_xlabel('Switch Index')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_title('Final Accuracy per Permutation')
    axes[2].set_xlabel('Permutation Cycle')
    axes[2].set_ylabel('Final Accuracy (%)')
    axes[2].legend(fontsize=7)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


# =============================================================================
# Main Entry Point
# =============================================================================


def run_full_experiment(
    config: Optional[ExperimentConfigV2] = None,
    verbose: bool = True,
):
    """Run the complete experiment."""
    if config is None:
        config = ExperimentConfigV2()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    print(f"Total epochs: {config.total_epochs}")
    print(f"Schedule: N={config.n_epochs_per_switch}, K={config.n_switches_per_permutation}, "
          f"M={config.n_permutation_cycles}")
    print(f"Optimizers: {config.optimizers}")
    print(f"Start with: {'CIFAR-10' if config.start_with_cifar else 'MNIST'}")
    print(f"Whitening: {config.use_whitening}, Aug: {config.use_augmentation}, "
          f"Compile: {config.use_compile}, AMP: {config.use_amp}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb:
        if not WANDB_AVAILABLE:
            print("Warning: wandb not installed.")
        else:
            wandb_run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                config={
                    "version": "v2-speedrun",
                    "n_epochs_per_switch": config.n_epochs_per_switch,
                    "n_switches_per_permutation": config.n_switches_per_permutation,
                    "n_permutation_cycles": config.n_permutation_cycles,
                    "total_epochs": config.total_epochs,
                    "batch_size": config.batch_size,
                    "lr_sgd": config.lr_sgd,
                    "lr_adam": config.lr_adam,
                    "lr_muon": config.lr_muon,
                    "momentum": config.momentum,
                    "weight_decay": config.weight_decay,
                    "use_whitening": config.use_whitening,
                    "use_augmentation": config.use_augmentation,
                    "use_compile": config.use_compile,
                    "use_amp": config.use_amp,
                    "start_with_cifar": config.start_with_cifar,
                    "optimizers": config.optimizers,
                },
            )
            print(f"Wandb run: {wandb_run.url}")
    
    histories = {}
    for opt_name in config.optimizers:
        history = run_experiment_with_optimizer(
            opt_name, config, device, verbose=verbose, wandb_run=wandb_run
        )
        histories[opt_name] = history
    
    print("\n" + "="*60)
    print("Creating visualizations...")
    
    results_path = config.output_dir / 'plasticity_collapse_v2_results.png'
    analysis_path = config.output_dir / 'plasticity_analysis_v2.png'
    
    visualize_results(histories, config, save_path=results_path)
    visualize_plasticity_analysis(histories, config, save_path=analysis_path)
    
    if wandb_run is not None:
        wandb_run.log({
            "results_plot": wandb.Image(str(results_path)),
            "analysis_plot": wandb.Image(str(analysis_path)),
        })
        wandb_run.finish()
        print("Wandb run finished.")
    
    print("\n" + "="*60)
    print("Experiment complete!")
    print(f"Outputs saved to: {config.output_dir}")
    print("="*60)
    
    return histories


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Plasticity Collapse V2 (Speedrun)')
    parser.add_argument('-n', '--epochs-per-switch', type=int, default=5)
    parser.add_argument('-k', '--switches-per-permutation', type=int, default=4)
    parser.add_argument('-m', '--permutation-cycles', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr-sgd', type=float, default=0.1)
    parser.add_argument('--lr-adam', type=float, default=0.001)
    parser.add_argument('--lr-muon', type=float, default=0.02)
    parser.add_argument('--optimizers', type=str, nargs='+',
                        default=['sgd', 'adam', 'muon'],
                        choices=['sgd', 'adam', 'muon'])
    parser.add_argument('--no-whitening', action='store_true')
    parser.add_argument('--no-augmentation', action='store_true')
    parser.add_argument('--no-compile', action='store_true')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--start-with-cifar', action='store_true',
                        help='Start training on CIFAR-10 first instead of MNIST')
    parser.add_argument('-o', '--output-dir', type=str, default=str(Path(__file__).parent))
    parser.add_argument('-q', '--quiet', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-project', type=str, default='continual-learning')
    parser.add_argument('--wandb-entity', type=str, default=None)
    
    args = parser.parse_args()
    
    config = ExperimentConfigV2(
        n_epochs_per_switch=args.epochs_per_switch,
        n_switches_per_permutation=args.switches_per_permutation,
        n_permutation_cycles=args.permutation_cycles,
        batch_size=args.batch_size,
        lr_sgd=args.lr_sgd,
        lr_adam=args.lr_adam,
        lr_muon=args.lr_muon,
        optimizers=tuple(args.optimizers),
        use_whitening=not args.no_whitening,
        use_augmentation=not args.no_augmentation,
        use_compile=not args.no_compile,
        use_amp=not args.no_amp,
        start_with_cifar=args.start_with_cifar,
        output_dir=Path(args.output_dir),
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    
    run_full_experiment(config, verbose=not args.quiet)


if __name__ == '__main__':
    main()
