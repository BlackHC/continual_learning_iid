"""
Experiment Title: Timescale & Structure in Continual Learning

This experiment explores two related hypotheses:
1. Ordered/Structured Dropout (Matryoshka-style) forces a hierarchy of features, where
   lower-index neurons learn "core" features and higher-index neurons learn details.
2. Timescale-based Learning Rates allows different parts of the network to learn at
   different speeds (plasticity vs stability).

Hypothesis: Combining these (Slow Core + Fast Tail) will improve continual learning
by protecting fundamental representations while allowing adaptation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple
import copy
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, Dataset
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
    """Configuration for the experiment."""
    # Experiment settings
    seed: int = 42
    num_tasks: int = 5
    epochs_per_task: int = 5
    batch_size: int = 64
    
    # Model settings
    hidden_sizes: List[int] = field(default_factory=lambda: [400, 400])
    
    # Optimization
    base_lr: float = 0.05
    momentum: float = 0.9
    optimizer: str = "sgd"  # 'sgd' or 'adam'
    
    # Timescale settings
    # 'constant': All units same LR
    # 'decay': LR decreases with index (Core=Fast, Tail=Slow) -- wait, normally Core=Slow
    # 'growth': LR increases with index (Core=Slow, Tail=Fast)
    timescale_mode: str = "constant" 
    timescale_rate: float = 1.0  # Factor for geometric progression or similar
    timescale_min: float = 0.1   # Minimum scaling factor
    timescale_max: float = 10.0  # Maximum scaling factor
    
    # Dropout settings
    # 'none': No dropout
    # 'random': Standard dropout
    # 'ordered': Drop tail units (Matryoshka style)
    dropout_mode: str = "none"
    dropout_p: float = 0.0
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "continual-learning"
    wandb_entity: Optional[str] = None
    
    @property
    def experiment_name(self) -> str:
        return f"ts_{self.timescale_mode}_drop_{self.dropout_mode}"


# =============================================================================
# Device & Data
# =============================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

@dataclass
class Task:
    classes: List[int]
    train: Dataset
    test: Dataset

def get_split_mnist(num_tasks: int = 5) -> List[Task]:
    """Create Split MNIST tasks."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_data = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    classes_per_task = 10 // num_tasks
    tasks = []
    
    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        
        # Filter by class
        train_indices = [i for i, (_, label) in enumerate(train_data) if label in task_classes]
        test_indices = [i for i, (_, label) in enumerate(test_data) if label in task_classes]
        
        tasks.append(Task(
            classes=task_classes,
            train=Subset(train_data, train_indices),
            test=Subset(test_data, test_indices)
        ))
    
    return tasks


# =============================================================================
# Model Components
# =============================================================================

class OrderedDropout(nn.Module):
    """
    Applies ordered dropout.
    With probability p, we keep only the first k units, where k ~ U[1, D].
    Actually, usually it is: With probability p, apply dropout.
    If applying dropout, sample k.
    
    Here we implement:
    For each sample/batch, we generate a mask that keeps indices 0..k
    and drops k+1..D.
    
    To make it comparable to standard dropout with rate p, the expected number
    of active units should be (1-p)*D.
    If we sample k ~ U[0, D], expected active is 0.5*D.
    
    We'll use a simplified version:
    - active_rate = 1 - p
    - We want E[k] = active_rate * D.
    - We draw k from a distribution centered at active_rate * D?
    
    Simpler "Nested Dropout" (Rippel et al):
    - Just random k ~ U[0, D] corresponds to p=0.5.
    
    Let's implement a 'structured' mode where we support arbitrary p:
    We generate a mask M where M_i = 1 if i < k, 0 else.
    To match rate p:
    k = D if rand() > p else random.randint(1, D)
    Wait, standard dropout drops units independently.
    
    Let's stick to the "Matryoshka" intuition:
    We want the network to be robust to truncation.
    So during training, we randomly truncate the layer width.
    Width k ~ Uniform[min_width, D].
    """
    
    def __init__(self, p: float = 0.5, min_keep_ratio: float = 0.5):
        super().__init__()
        self.p = p
        self.min_keep_ratio = min_keep_ratio
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return x
            
        # Apply ordered dropout with probability p
        if torch.rand(1).item() > self.p:
            return x
            
        B, D = x.shape
        min_dim = int(D * self.min_keep_ratio)
        max_dim = D
        
        # Random width
        k = torch.randint(min_dim, max_dim + 1, (1,)).item()
        
        # Create mask
        mask = torch.zeros(D, device=x.device)
        mask[:k] = 1.0
        
        # Scale to maintain magnitude
        scale = D / k
        
        # if random.random() < 0.001:
        #     print(f"OrderedDropout: D={D}, k={k}, scale={scale:.2f}")
        
        return x * mask * scale

class TimescaleMLP(nn.Module):
    """
    MLP that supports timescale-based gradient scaling.
    """
    
    def __init__(self, input_size=784, hidden_sizes=[400, 400], num_classes=10, 
                 timescale_mode='constant', timescale_rate=1.0, 
                 dropout_mode='none', dropout_p=0.0):
        super().__init__()
        self.hidden_sizes = hidden_sizes
        self.timescale_mode = timescale_mode
        self.timescale_rate = timescale_rate
        
        layers = []
        in_dim = input_size
        
        self.layer_scales = [] # Store scale vectors for each layer
        
        for i, h in enumerate(hidden_sizes):
            linear = nn.Linear(in_dim, h)
            layers.append(linear)
            
            # Add dropout
            if dropout_mode == 'random':
                layers.append(nn.Dropout(dropout_p))
            elif dropout_mode == 'ordered':
                layers.append(OrderedDropout(p=dropout_p))
            
            layers.append(nn.ReLU())
            
            # Calculate timescale scales for this layer's OUTPUT
            # (We apply timescale to the neurons of this layer)
            scales = self._compute_scales(h)
            self.layer_scales.append(scales)
            
            in_dim = h
            
        self.head = nn.Linear(in_dim, num_classes)
        layers.append(self.head)
        # Head usually doesn't have timescales (or should it?)
        # Let's keep head uniform for now.
        self.layer_scales.append(None)
        
        self.net = nn.Sequential(*layers)
        
    def _compute_scales(self, dim: int) -> torch.Tensor:
        """Compute scale factors for a layer of size dim."""
        indices = torch.arange(dim).float()
        normalized_indices = indices / (dim - 1) if dim > 1 else torch.zeros(1)
        
        if self.timescale_mode == 'constant':
            return torch.ones(dim)
        
        elif self.timescale_mode == 'growth':
            # Low index = Slow (Small scale), High index = Fast (Large scale)
            # scale = min + (max-min) * idx
            # Actually use exponential? 
            # Let's use simple linear or exponential interpolation based on rate.
            # If rate > 1, it's growth.
            # Let's use the standard "rate" parameter as the ratio max/min?
            pass
            
        # Let's adhere to the config semantic:
        # timescale_rate is a slope or base.
        # Simple implementation: linear interpolation between 1/R and R?
        # Or better: Config passes min and max directly.
        
        # For now, let's assume the user configures min/max outside and we just implement logic here
        # But wait, I need the config.
        # Let's use a standard exponential curve: scale = base ^ index
        
        return torch.ones(dim) # Placeholder, logic moved to set_scales

    def set_scales(self, min_scale: float, max_scale: float, mode: str):
        """Precompute scales based on min/max."""
        self.layer_scales = []
        
        # Iterate over Linear layers in Sequential
        linear_indices = [i for i, m in enumerate(self.net) if isinstance(m, nn.Linear)]
        
        # We only apply timescales to hidden layers, not the final head?
        # Or maybe head too? Let's apply to hidden layers only first.
        
        for idx in linear_indices[:-1]: # Skip last linear (head)
            layer = self.net[idx]
            dim = layer.out_features
            
            indices = torch.arange(dim).float()
            # 0 to 1
            progress = indices / (dim - 1) if dim > 1 else torch.zeros(1)
            
            if mode == 'growth':
                # Core (0) is Slow (min), Tail (1) is Fast (max)
                scales = min_scale + (max_scale - min_scale) * progress
            elif mode == 'decay':
                # Core (0) is Fast (max), Tail (1) is Slow (min)
                scales = max_scale - (max_scale - min_scale) * progress
            else: # constant
                scales = torch.ones(dim)
                
            self.layer_scales.append(scales)
            
        # For the head, no scaling (None)
        self.layer_scales.append(None)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)
    
    def apply_gradient_scaling(self, device):
        """Apply the computed scales to the gradients of the Linear layers."""
        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        
        # Check alignment
        if len(linear_layers) != len(self.layer_scales):
            # Maybe some mismatch if dropout is separate module
            # self.layer_scales was built based on linear_indices in set_scales
            # Re-verify
            return

        for i, layer in enumerate(linear_layers):
            scales = self.layer_scales[i]
            if scales is None:
                continue
                
            scales = scales.to(device)
            
            # layer.weight is (out, in)
            # We want to scale the 'out' dimension (rows)
            # grad is same shape
            if layer.weight.grad is not None:
                # scale shape (out,) -> (out, 1) to broadcast over input dim
                layer.weight.grad.data.mul_(scales.view(-1, 1))
                
            if layer.bias is not None and layer.bias.grad is not None:
                layer.bias.grad.data.mul_(scales)


# =============================================================================
# Training Functions
# =============================================================================

def train_task(
    model: TimescaleMLP,
    task: Task,
    config: ExperimentConfig,
    device: torch.device,
    task_idx: int
):
    """Train on a single task."""
    model.train()
    
    train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
    
    if config.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=config.base_lr, momentum=config.momentum)
    elif config.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=config.base_lr)
    
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(config.epochs_per_task):
        total_loss = 0
        correct = 0
        total = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            
            # Apply timescale scaling to gradients
            if config.timescale_mode != 'constant':
                model.apply_gradient_scaling(device)
            
            # Clip gradients to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
            
        avg_loss = total_loss / total
        acc = correct / total
        print(f"  Task {task_idx+1}, Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.4f}")

@torch.no_grad()
def evaluate(model: nn.Module, tasks: List[Task], device: torch.device) -> Tuple[List[float], List[float]]:
    model.eval()
    accuracies = []
    masked_accuracies = []
    
    for task_idx, task in enumerate(tasks):
        loader = DataLoader(task.test, batch_size=256, shuffle=False)
        correct = 0
        correct_masked = 0
        total = 0
        
        task_classes = torch.tensor(task.classes, device=device)
        
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            
            # Standard accuracy (Class Incremental)
            correct += (logits.argmax(dim=1) == y).sum().item()
            
            # Masked accuracy (Task Incremental)
            # Mask out logits not in this task
            mask = torch.ones_like(logits) * -float('inf')
            mask[:, task_classes] = 0
            masked_logits = logits + mask
            correct_masked += (masked_logits.argmax(dim=1) == y).sum().item()
            
            total += x.size(0)
            
        accuracies.append(correct / total if total > 0 else 0)
        masked_accuracies.append(correct_masked / total if total > 0 else 0)
        
    return accuracies, masked_accuracies

# =============================================================================
# Main Experiment Loop
# =============================================================================

def run_experiment(config: ExperimentConfig):
    # Setup
    config.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    # Wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['timescales', 'structured_dropout'],
            config=config.__dict__,
            name=f"{config.experiment_name}_{random.randint(1000,9999)}"
        )
    
    # Data
    tasks = get_split_mnist(num_tasks=config.num_tasks)
    
    # Model
    model = TimescaleMLP(
        hidden_sizes=config.hidden_sizes,
        timescale_mode=config.timescale_mode,
        dropout_mode=config.dropout_mode,
        dropout_p=config.dropout_p
    ).to(device)
    
    # Init scales
    if config.timescale_mode != 'constant':
        model.set_scales(config.timescale_min, config.timescale_max, config.timescale_mode)
    
    # Metrics
    accuracy_matrix = np.zeros((config.num_tasks, config.num_tasks)) # rows=train_task, cols=test_task
    masked_matrix = np.zeros((config.num_tasks, config.num_tasks))
    
    print(f"Starting Experiment: {config.experiment_name}")
    print(f"Timescale: {config.timescale_mode} ({config.timescale_min} -> {config.timescale_max})")
    print(f"Dropout: {config.dropout_mode} (p={config.dropout_p})")
    
    for task_idx in range(config.num_tasks):
        print(f"\nTraining Task {task_idx+1}...")
        
        train_task(model, tasks[task_idx], config, device, task_idx)
        
        # Evaluate
        accs, masked_accs = evaluate(model, tasks, device)
        accuracy_matrix[task_idx, :] = accs
        masked_matrix[task_idx, :] = masked_accs
        
        avg_acc = np.mean(accs[:task_idx+1])
        avg_mask = np.mean(masked_accs[:task_idx+1])
        
        print(f"Post-Task {task_idx+1} Class-Inc Acc: {[f'{a:.3f}' for a in accs]}")
        print(f"Post-Task {task_idx+1} Task-Inc Acc:  {[f'{a:.3f}' for a in masked_accs]}")
        print(f"Average (seen): Class-Inc={avg_acc:.3f}, Task-Inc={avg_mask:.3f}")
        
        if wandb_run:
            wandb_run.log({
                "task": task_idx + 1,
                "avg_accuracy_seen": avg_acc,
                "avg_masked_seen": avg_mask,
                **{f"acc_task_{i+1}": a for i, a in enumerate(accs)},
                **{f"mask_acc_task_{i+1}": a for i, a in enumerate(masked_accs)}
            })

    # Analysis
    avg_acc = np.mean(accuracy_matrix[-1, :])
    avg_mask = np.mean(masked_matrix[-1, :])
    backward_transfer = np.mean([accuracy_matrix[-1, i] - accuracy_matrix[i, i] for i in range(config.num_tasks-1)])
    
    print("\nFinal Results:")
    print(f"Final Class-Inc Accuracy: {avg_acc:.4f}")
    print(f"Final Task-Inc Accuracy: {avg_mask:.4f}")
    print(f"Backward Transfer: {backward_transfer:.4f}")
    
    # Plotting
    plt.figure(figsize=(10, 6))
    for t in range(config.num_tasks):
        plt.plot(range(t, config.num_tasks), masked_matrix[t:, t], 'o-', label=f'Task {t+1}')
    
    plt.xlabel('Training Task Index')
    plt.ylabel('Task-Incremental Accuracy')
    plt.title(f'Forgetting Curves (Task-Incremental)\n{config.experiment_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = config.output_dir / f"{config.experiment_name}_forgetting_masked.png"
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    
    if wandb_run:
        wandb_run.log({
            "final_avg_accuracy": avg_acc,
            "final_masked_accuracy": avg_mask,
            "backward_transfer": backward_transfer,
            "forgetting_plot": wandb.Image(str(save_path))
        })
        wandb_run.finish()

    return avg_acc

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['constant', 'growth', 'decay'], default='growth')
    parser.add_argument('--dropout', type=str, choices=['none', 'random', 'ordered'], default='ordered')
    parser.add_argument('--dropout-p', type=float, default=0.2)
    parser.add_argument('--scale-min', type=float, default=0.1)
    parser.add_argument('--scale-max', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-wandb', action='store_true')
    
    args = parser.parse_args()
    
    config = ExperimentConfig(
        timescale_mode=args.mode,
        timescale_min=args.scale_min,
        timescale_max=args.scale_max,
        dropout_mode=args.dropout,
        dropout_p=args.dropout_p,
        seed=args.seed,
        use_wandb=not args.no_wandb
    )
    
    run_experiment(config)

if __name__ == "__main__":
    main()

