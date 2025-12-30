"""
Plasticity Collapse Experiment V3: Channel Masking on CIFAR-10.

This version explores plasticity through progressive channel exposure:
- Train on R only, then G only, then B only
- Then RG, RB, GB combinations
- Finally full RGB
- Compare against training directly on RGB

The hypothesis: Does progressive channel exposure affect the network's
ability to learn and adapt compared to training on full RGB?

Experimental conditions:
1. Progressive: R → G → B → RG → RB → GB → RGB
2. Baseline: Train on RGB throughout
3. Optionally: Custom channel schedules

Uses the speedrun architecture from V2.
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
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    
    original_shape = G.shape
    G = G.reshape(G.shape[0], -1)
    
    transposed = False
    if G.shape[0] < G.shape[1]:
        G = G.T
        transposed = True
    
    G = G / (G.norm() + 1e-7)
    
    for _ in range(steps):
        A = G @ G.T
        B = b * A + c * A @ A
        G = a * G + B @ G
    
    if transposed:
        G = G.T
    
    return G.reshape(original_shape)


class Muon(optim.Optimizer):
    """Muon optimizer with Newton-Schulz orthogonalization."""
    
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
                
                if p.ndim == 4 and p.shape[0] >= 4 and p.shape[1] >= 4:
                    g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                
                p.add_(g, alpha=-lr)


# =============================================================================
# Speedrun Architecture Components
# =============================================================================


class Whitening(nn.Module):
    """Whitening layer that decorrelates input features."""
    
    def __init__(self, num_features: int = 3, kernel_size: int = 2):
        super().__init__()
        self.kernel_size = kernel_size
        out_features = num_features * kernel_size * kernel_size
        self.conv = nn.Conv2d(
            num_features, out_features, kernel_size,
            stride=kernel_size, padding=0, bias=True
        )
        nn.init.eye_(self.conv.weight.view(out_features, -1))
        nn.init.zeros_(self.conv.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)
    
    @torch.no_grad()
    def init_from_data(self, images: Tensor):
        """Initialize whitening from a batch of images."""
        B, C, H, W = images.shape
        k = self.kernel_size
        original_device = images.device
        
        images_cpu = images.cpu()
        
        patches = F.unfold(images_cpu, kernel_size=k, stride=k)
        patches = patches.transpose(1, 2).reshape(-1, C * k * k)
        
        mean = patches.mean(dim=0)
        centered = patches - mean
        cov = (centered.T @ centered) / (patches.shape[0] - 1)
        
        eigenvalues, eigenvectors = torch.linalg.eigh(cov + 1e-5 * torch.eye(cov.shape[0]))
        
        D_inv_sqrt = torch.diag(1.0 / torch.sqrt(eigenvalues + 1e-5))
        W = eigenvectors @ D_inv_sqrt @ eigenvectors.T
        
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
    """CIFAR-10 Speedrun-style architecture."""
    
    def __init__(self, num_classes: int = 10, use_whitening: bool = False):
        super().__init__()
        self.use_whitening = use_whitening
        
        if use_whitening:
            self.whiten = Whitening(num_features=3, kernel_size=2)
            in_ch = 12
        else:
            self.whiten = None
            in_ch = 3
        
        self.conv1 = ConvBN(in_ch, 64, 3, 1, 1)
        self.block1 = ConvBlock(64)
        
        self.conv2 = ConvBN(64, 128, 3, 1, 1)
        self.pool1 = nn.MaxPool2d(2)
        self.block2 = ConvBlock(128)
        
        self.conv3 = ConvBN(128, 256, 3, 1, 1)
        self.pool2 = nn.MaxPool2d(2)
        self.block3 = ConvBlock(256)
        
        self.conv4 = ConvBN(256, 256, 3, 1, 1)
        self.block4 = ConvBlock(256)
        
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
    
    def forward(self, x: Tensor) -> Tensor:
        if self.whiten is not None:
            x = self.whiten(x)
        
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
        
        x = F.adaptive_max_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.head(x)
        return x
    
    def init_whitening(self, dataloader: DataLoader, device: torch.device):
        """Initialize whitening layer from training data."""
        if self.whiten is None:
            return
        
        images_list = []
        for x, _ in dataloader:
            images_list.append(x.to(device))
            if len(images_list) * x.size(0) >= 5000:
                break
        
        images = torch.cat(images_list, dim=0)[:5000]
        self.whiten.init_from_data(images)
        print(f"Whitening initialized from {images.shape[0]} images")


# =============================================================================
# Channel Masking Dataset
# =============================================================================


# Channel configurations
CHANNEL_CONFIGS = {
    'R': (0,),
    'G': (1,),
    'B': (2,),
    'RG': (0, 1),
    'RB': (0, 2),
    'GB': (1, 2),
    'RGB': (0, 1, 2),
}

# Default progressive schedule
DEFAULT_PROGRESSIVE_SCHEDULE = ['R', 'G', 'B', 'RG', 'RB', 'GB', 'RGB']


class ChannelMaskedDataset(Dataset):
    """Dataset wrapper that masks certain channels."""
    
    def __init__(
        self,
        dataset: Dataset,
        active_channels: tuple[int, ...] = (0, 1, 2),
        augment: bool = False,
    ):
        self.dataset = dataset
        self.active_channels = active_channels
        self.augment = augment
    
    def set_active_channels(self, channels: tuple[int, ...]):
        """Set which channels are active (unmasked)."""
        self.active_channels = channels
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        
        # Apply augmentation
        if self.augment:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[2])
            
            # Random crop with padding
            pad = 4
            x = F.pad(x, [pad, pad, pad, pad], mode='reflect')
            i = torch.randint(0, 2 * pad, (1,)).item()
            j = torch.randint(0, 2 * pad, (1,)).item()
            x = x[:, i:i+32, j:j+32]
        
        # Apply channel masking - zero out inactive channels
        mask = torch.zeros(3, 1, 1)
        for ch in self.active_channels:
            mask[ch] = 1.0
        x = x * mask
        
        return x, y


# =============================================================================
# Data Loading
# =============================================================================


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
class ExperimentConfigV3:
    """Configuration for the channel masking experiment."""
    
    # Training schedule
    epochs_per_phase: int = 10
    channel_schedule: tuple[str, ...] = tuple(DEFAULT_PROGRESSIVE_SCHEDULE)
    
    # Training hyperparameters
    batch_size: int = 512
    lr_sgd: float = 0.1
    lr_adam: float = 0.001
    lr_muon: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 1e-4
    
    # Model
    num_classes: int = 10
    use_whitening: bool = False  # Disabled by default (interferes with channel masking)
    
    # Optimizers to test
    optimizers: tuple[str, ...] = ('sgd', 'adam', 'muon')
    
    # Training options
    use_augmentation: bool = True
    use_compile: bool = True
    use_amp: bool = True
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None
    
    @property
    def total_epochs(self) -> int:
        return self.epochs_per_phase * len(self.channel_schedule)
    
    @property
    def n_phases(self) -> int:
        return len(self.channel_schedule)


# =============================================================================
# Results Tracking
# =============================================================================


@dataclass
class TrainingHistoryV3:
    """Tracks training history for analysis."""
    
    epochs: list[int] = field(default_factory=list)
    phase: list[int] = field(default_factory=list)
    channel_config: list[str] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    # Accuracy on test set with current channel config
    current_accuracy: list[float] = field(default_factory=list)
    # Accuracy on test set with full RGB (the real metric)
    rgb_accuracy: list[float] = field(default_factory=list)
    
    def add_entry(
        self,
        epoch: int,
        phase_idx: int,
        channels: str,
        loss: float,
        current_acc: float,
        rgb_acc: float,
    ):
        self.epochs.append(epoch)
        self.phase.append(phase_idx)
        self.channel_config.append(channels)
        self.train_loss.append(loss)
        self.current_accuracy.append(current_acc)
        self.rgb_accuracy.append(rgb_acc)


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
    config: ExperimentConfigV3,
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
    config: ExperimentConfigV3,
    device: torch.device,
    schedule: tuple[str, ...],
    condition_name: str,
    verbose: bool = True,
    wandb_run: Optional["wandb.sdk.wandb_run.Run"] = None,
) -> TrainingHistoryV3:
    """Run the experiment with a specific optimizer and channel schedule."""
    print(f"\n{'='*60}")
    print(f"Running {condition_name} with {optimizer_name.upper()}")
    print(f"Schedule: {' → '.join(schedule)}")
    print(f"{'='*60}")
    
    # Initialize model
    model = SpeedrunNet(
        num_classes=config.num_classes,
        use_whitening=config.use_whitening,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    if device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
    
    compiled = False
    if config.use_compile and hasattr(torch, 'compile'):
        try:
            model = torch.compile(model, mode='reduce-overhead')
            compiled = True
            print("Model compiled with torch.compile")
        except Exception as e:
            print(f"torch.compile not available: {e}")
    
    optimizer = create_optimizer(optimizer_name, model, config)
    
    scaler = None
    if config.use_amp and device.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda')
        print("Using AMP (FP16)")
    
    # Load datasets
    cifar_train_raw = get_cifar10(train=True)
    cifar_test_raw = get_cifar10(train=False)
    
    # Wrapped datasets (start with RGB for initialization)
    cifar_train = ChannelMaskedDataset(
        cifar_train_raw, 
        active_channels=(0, 1, 2),
        augment=config.use_augmentation
    )
    cifar_test_current = ChannelMaskedDataset(
        cifar_test_raw,
        active_channels=(0, 1, 2),
        augment=False
    )
    # Full RGB test set for consistent evaluation
    cifar_test_rgb = ChannelMaskedDataset(
        cifar_test_raw,
        active_channels=(0, 1, 2),
        augment=False
    )
    
    # Create dataloaders
    num_workers = 4 if device.type == 'cuda' else 0
    pin_memory = device.type == 'cuda'
    
    train_loader = DataLoader(
        cifar_train, batch_size=config.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader_current = DataLoader(
        cifar_test_current, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader_rgb = DataLoader(
        cifar_test_rgb, batch_size=config.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    # Initialize whitening if enabled
    if config.use_whitening and not compiled:
        model.init_whitening(train_loader, device)
    
    history = TrainingHistoryV3()
    global_epoch = 0
    
    # Initial evaluation
    rgb_acc_0 = evaluate(model, test_loader_rgb, device)
    history.add_entry(
        epoch=0, phase_idx=-1, channels='init',
        loss=float('nan'), current_acc=rgb_acc_0, rgb_acc=rgb_acc_0
    )
    
    log_prefix = f"{condition_name}/{optimizer_name}"
    if wandb_run is not None:
        wandb_run.log({
            f"{log_prefix}/epoch": 0,
            f"{log_prefix}/rgb_accuracy": rgb_acc_0,
        })
    
    if verbose:
        print(f"Epoch 0 (init): RGB Acc={rgb_acc_0*100:.1f}%")
    
    # Training loop
    for phase_idx, channel_name in enumerate(schedule):
        channels = CHANNEL_CONFIGS[channel_name]
        
        # Update datasets with new channel config
        cifar_train.set_active_channels(channels)
        cifar_test_current.set_active_channels(channels)
        
        if verbose:
            print(f"\n--- Phase {phase_idx + 1}/{len(schedule)}: {channel_name} "
                  f"(channels {channels}) ---")
        
        for epoch_in_phase in range(config.epochs_per_phase):
            global_epoch += 1
            
            loss = train_epoch(model, train_loader, optimizer, device, scaler)
            current_acc = evaluate(model, test_loader_current, device)
            rgb_acc = evaluate(model, test_loader_rgb, device)
            
            history.add_entry(
                epoch=global_epoch, phase_idx=phase_idx, channels=channel_name,
                loss=loss, current_acc=current_acc, rgb_acc=rgb_acc
            )
            
            if wandb_run is not None:
                wandb_run.log({
                    f"{log_prefix}/epoch": global_epoch,
                    f"{log_prefix}/train_loss": loss,
                    f"{log_prefix}/current_accuracy": current_acc,
                    f"{log_prefix}/rgb_accuracy": rgb_acc,
                    f"{log_prefix}/phase": phase_idx,
                    f"{log_prefix}/channel_config": channel_name,
                })
            
            if verbose:
                print(f"  Epoch {global_epoch}: loss={loss:.4f}, "
                      f"{channel_name} Acc={current_acc*100:.1f}%, "
                      f"RGB Acc={rgb_acc*100:.1f}%")
    
    return history


def run_full_experiment(
    config: Optional[ExperimentConfigV3] = None,
    verbose: bool = True,
):
    """Run the complete experiment with progressive and baseline conditions."""
    if config is None:
        config = ExperimentConfigV3()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    print(f"Using device: {device}")
    print(f"Progressive schedule: {' → '.join(config.channel_schedule)}")
    print(f"Epochs per phase: {config.epochs_per_phase}")
    print(f"Total epochs (progressive): {config.total_epochs}")
    print(f"Optimizers: {config.optimizers}")
    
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
                    "version": "v3-channel-masking",
                    "epochs_per_phase": config.epochs_per_phase,
                    "channel_schedule": config.channel_schedule,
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
                    "optimizers": config.optimizers,
                },
            )
            print(f"Wandb run: {wandb_run.url}")
    
    all_histories = {}
    
    for opt_name in config.optimizers:
        # Run progressive experiment
        progressive_history = run_experiment_with_optimizer(
            opt_name, config, device,
            schedule=config.channel_schedule,
            condition_name="progressive",
            verbose=verbose,
            wandb_run=wandb_run,
        )
        all_histories[f"progressive_{opt_name}"] = progressive_history
        
        # Run baseline (RGB only) with same total epochs
        baseline_schedule = tuple(['RGB'] * len(config.channel_schedule))
        baseline_history = run_experiment_with_optimizer(
            opt_name, config, device,
            schedule=baseline_schedule,
            condition_name="baseline",
            verbose=verbose,
            wandb_run=wandb_run,
        )
        all_histories[f"baseline_{opt_name}"] = baseline_history
    
    print("\n" + "="*60)
    print("Creating visualizations...")
    
    results_path = config.output_dir / 'plasticity_collapse_v3_results.png'
    analysis_path = config.output_dir / 'plasticity_analysis_v3.png'
    
    visualize_results(all_histories, config, save_path=results_path)
    visualize_comparison(all_histories, config, save_path=analysis_path)
    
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
    
    return all_histories


# =============================================================================
# Visualization
# =============================================================================


def visualize_results(
    histories: dict[str, TrainingHistoryV3],
    config: ExperimentConfigV3,
    save_path: Optional[Path] = None,
):
    """Visualize training results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Plasticity V3: Channel Masking on CIFAR-10',
                 fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c', 'muon': '#3498db'}
    
    # Phase boundaries
    phase_epochs = [config.epochs_per_phase * (i + 1) 
                    for i in range(len(config.channel_schedule) - 1)]
    
    # Plot progressive results
    for key, history in histories.items():
        if not key.startswith('progressive_'):
            continue
        opt_name = key.replace('progressive_', '')
        color = colors.get(opt_name, '#9b59b6')
        epochs = np.array(history.epochs)
        
        axes[0, 0].plot(epochs, np.array(history.rgb_accuracy) * 100,
                        color=color, label=f'{opt_name.upper()}',
                        linewidth=2, alpha=0.8)
        
        valid_mask = ~np.isnan(history.train_loss)
        if valid_mask.any():
            axes[0, 1].plot(epochs[valid_mask], np.array(history.train_loss)[valid_mask],
                            color=color, label=f'{opt_name.upper()}',
                            linewidth=2, alpha=0.8)
    
    # Plot baseline results
    for key, history in histories.items():
        if not key.startswith('baseline_'):
            continue
        opt_name = key.replace('baseline_', '')
        color = colors.get(opt_name, '#9b59b6')
        epochs = np.array(history.epochs)
        
        axes[1, 0].plot(epochs, np.array(history.rgb_accuracy) * 100,
                        color=color, label=f'{opt_name.upper()}',
                        linewidth=2, alpha=0.8)
        
        valid_mask = ~np.isnan(history.train_loss)
        if valid_mask.any():
            axes[1, 1].plot(epochs[valid_mask], np.array(history.train_loss)[valid_mask],
                            color=color, label=f'{opt_name.upper()}',
                            linewidth=2, alpha=0.8)
    
    # Add phase boundaries to progressive plots
    for ax in [axes[0, 0], axes[0, 1]]:
        for i, pe in enumerate(phase_epochs):
            ax.axvline(x=pe, color='gray', linestyle='--', alpha=0.5, linewidth=1)
            if i < len(config.channel_schedule) - 1:
                ax.text(pe, ax.get_ylim()[1] * 0.95, config.channel_schedule[i],
                        fontsize=8, ha='right', va='top', alpha=0.7)
    
    # Configure axes
    axes[0, 0].set_title('Progressive: RGB Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Progressive: Training Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Baseline (RGB only): RGB Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].legend(loc='lower right')
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Baseline (RGB only): Training Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend(loc='upper right')
    axes[1, 1].grid(True, alpha=0.3)
    
    fig.text(0.5, 0.02,
             f'Schedule: {" → ".join(config.channel_schedule)} | '
             f'{config.epochs_per_phase} epochs/phase',
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def visualize_comparison(
    histories: dict[str, TrainingHistoryV3],
    config: ExperimentConfigV3,
    save_path: Optional[Path] = None,
):
    """Compare progressive vs baseline training."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Progressive vs Baseline Comparison', fontsize=14, fontweight='bold')
    
    colors = {'sgd': '#2ecc71', 'adam': '#e74c3c', 'muon': '#3498db'}
    
    # Direct comparison plot
    for opt_name in config.optimizers:
        color = colors.get(opt_name, '#9b59b6')
        
        prog_key = f'progressive_{opt_name}'
        base_key = f'baseline_{opt_name}'
        
        if prog_key in histories and base_key in histories:
            prog = histories[prog_key]
            base = histories[base_key]
            
            epochs_prog = np.array(prog.epochs)
            epochs_base = np.array(base.epochs)
            
            axes[0].plot(epochs_prog, np.array(prog.rgb_accuracy) * 100,
                         color=color, linestyle='-',
                         label=f'{opt_name.upper()} Progressive',
                         linewidth=2, alpha=0.8)
            axes[0].plot(epochs_base, np.array(base.rgb_accuracy) * 100,
                         color=color, linestyle='--',
                         label=f'{opt_name.upper()} Baseline',
                         linewidth=2, alpha=0.6)
    
    # Phase-by-phase accuracy change (progressive only)
    for opt_name in config.optimizers:
        color = colors.get(opt_name, '#9b59b6')
        prog_key = f'progressive_{opt_name}'
        
        if prog_key in histories:
            prog = histories[prog_key]
            phases = np.array(prog.phase)
            rgb_acc = np.array(prog.rgb_accuracy)
            
            phase_changes = []
            phase_names = []
            
            for p in range(len(config.channel_schedule)):
                mask = phases == p
                if mask.sum() > 0:
                    accs = rgb_acc[mask]
                    phase_changes.append((accs[-1] - accs[0]) * 100)
                    phase_names.append(config.channel_schedule[p])
            
            x_pos = np.arange(len(phase_changes))
            width = 0.8 / len(config.optimizers)
            opt_idx = list(config.optimizers).index(opt_name)
            offset = (opt_idx - len(config.optimizers) / 2 + 0.5) * width
            
            axes[1].bar(x_pos + offset, phase_changes, width,
                        label=opt_name.upper(), color=color, alpha=0.7)
    
    axes[1].set_xticks(np.arange(len(config.channel_schedule)))
    axes[1].set_xticklabels(config.channel_schedule, rotation=45, ha='right')
    axes[1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Final accuracy comparison
    final_accs = {}
    for key, history in histories.items():
        final_accs[key] = history.rgb_accuracy[-1] * 100
    
    x_labels = []
    prog_vals = []
    base_vals = []
    bar_colors = []
    
    for opt_name in config.optimizers:
        prog_key = f'progressive_{opt_name}'
        base_key = f'baseline_{opt_name}'
        
        if prog_key in final_accs and base_key in final_accs:
            x_labels.append(opt_name.upper())
            prog_vals.append(final_accs[prog_key])
            base_vals.append(final_accs[base_key])
            bar_colors.append(colors.get(opt_name, '#9b59b6'))
    
    x_pos = np.arange(len(x_labels))
    width = 0.35
    
    axes[2].bar(x_pos - width/2, prog_vals, width, label='Progressive',
                color=bar_colors, alpha=0.8)
    axes[2].bar(x_pos + width/2, base_vals, width, label='Baseline',
                color=bar_colors, alpha=0.4, hatch='//')
    
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(x_labels)
    
    # Configure axes
    axes[0].set_title('RGB Accuracy Over Training')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend(fontsize=8, loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Accuracy Change per Phase (Progressive)')
    axes[1].set_xlabel('Phase')
    axes[1].set_ylabel('Accuracy Change (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_title('Final RGB Accuracy')
    axes[2].set_xlabel('Optimizer')
    axes[2].set_ylabel('Accuracy (%)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Plasticity V3: Channel Masking')
    parser.add_argument('-e', '--epochs-per-phase', type=int, default=10,
                        help='Epochs to train per channel configuration')
    parser.add_argument('--schedule', type=str, nargs='+',
                        default=DEFAULT_PROGRESSIVE_SCHEDULE,
                        choices=list(CHANNEL_CONFIGS.keys()),
                        help='Channel schedule (e.g., R G B RG RGB)')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr-sgd', type=float, default=0.1)
    parser.add_argument('--lr-adam', type=float, default=0.001)
    parser.add_argument('--lr-muon', type=float, default=0.02)
    parser.add_argument('--optimizers', type=str, nargs='+',
                        default=['sgd', 'muon'],
                        choices=['sgd', 'adam', 'muon'])
    parser.add_argument('--use-whitening', action='store_true',
                        help='Enable whitening (may interfere with channel masking)')
    parser.add_argument('--no-augmentation', action='store_true')
    parser.add_argument('--no-compile', action='store_true')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('-o', '--output-dir', type=str,
                        default=str(Path(__file__).parent))
    parser.add_argument('-q', '--quiet', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-project', type=str, default='continual-learning')
    parser.add_argument('--wandb-entity', type=str, default=None)
    
    args = parser.parse_args()
    
    config = ExperimentConfigV3(
        epochs_per_phase=args.epochs_per_phase,
        channel_schedule=tuple(args.schedule),
        batch_size=args.batch_size,
        lr_sgd=args.lr_sgd,
        lr_adam=args.lr_adam,
        lr_muon=args.lr_muon,
        optimizers=tuple(args.optimizers),
        use_whitening=args.use_whitening,
        use_augmentation=not args.no_augmentation,
        use_compile=not args.no_compile,
        use_amp=not args.no_amp,
        output_dir=Path(args.output_dir),
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    
    run_full_experiment(config, verbose=not args.quiet)


if __name__ == '__main__':
    main()


