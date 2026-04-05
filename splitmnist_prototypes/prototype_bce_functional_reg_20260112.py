"""
Prototype-Based Functional Regularization with BCE Loss for Continual Learning

This experiment extends the prototype-based functional regularization approach
to use BCE (Binary Cross-Entropy) loss instead of CrossEntropy.

Key idea:
- Train with BCE loss (each class output is independent via sigmoid)
- For functional regularization on generated prototype samples:
  - For classes that were SEEN when targets were captured: use actual predicted probs
  - For classes that were UNSEEN at that time: use 0 as target
  
This makes sense because:
- BCE treats each class as independent binary classification
- For old class prototypes, we want to preserve their predictions on seen classes
- For unseen classes, we want the model to output low probability (0) on old samples
  (old samples shouldn't activate new class outputs)

Example:
- Task 1 trains on classes 0,1
- After Task 1: capture probs for class 0,1 prototypes (only have probs for classes 0,1)
- During Task 2 (classes 2,3):
  - Generate samples for classes 0,1
  - Regularize: classes 0,1 use captured probs; classes 2,3 use target=0
  - This encourages: old samples shouldn't trigger new class outputs
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset, TensorDataset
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
    """Configuration for the BCE prototype functional regularization experiment."""
    # Training
    epochs_per_task: int = 2  # Testing if scaled BCE matches CE speed
    batch_size: int = 128
    lr: float = 0.01
    num_tasks: int = 5
    num_seeds: int = 3
    
    # Model
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    num_classes: int = 10
    
    # Prototype settings
    n_components: int = 10  # Number of principal components per class
    n_prototype_samples: int = 100  # Number of samples to generate per class
    reg_weight_base: float = 1.0  # Base weight for functional regularization
    use_bayesian_weight: bool = True  # Weight reg by evidence ratio
    add_residual_noise: bool = False  # Whether to add residual noise to generated samples
    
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
    """Simple MLP for MNIST classification with BCE-compatible output."""
    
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
        return self.net(x)  # Return logits (apply sigmoid externally for BCE)


# =============================================================================
# Data utilities
# =============================================================================

@dataclass
class Task:
    """Represents a single task in continual learning."""
    classes: list[int]
    train: Dataset
    test: Dataset


def get_mnist(train=True):
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return datasets.MNIST('./data', train=train, download=True, transform=transform)


def split_by_class(dataset, classes):
    """Get subset of dataset containing only specified classes."""
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


def create_tasks(num_tasks=5):
    """Create Split MNIST tasks."""
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    
    classes_per_task = 10 // num_tasks
    tasks = []
    
    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        train_subset = split_by_class(train_data, task_classes)
        test_subset = split_by_class(test_data, task_classes)
        tasks.append(Task(
            classes=task_classes,
            train=train_subset,
            test=test_subset,
        ))
    
    return tasks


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
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        
        # Eigenvalues from singular values
        eigenvalues = (S ** 2) / (n_samples - 1)
        
        # Take top K components
        k = min(self.n_components, len(eigenvalues))
        top_eigenvalues = eigenvalues[:k]
        top_eigenvectors = Vt[:k, :]
        
        # Scale eigenvectors by sqrt(eigenvalue) for N(0,I) sampling
        scaled_components = top_eigenvectors * np.sqrt(top_eigenvalues)[:, np.newaxis]
        
        # Residual variance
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
                         add_residual_noise: bool = True) -> np.ndarray:
        """Generate samples for a class using stored prototype."""
        proto = self.prototypes[class_id]
        
        z = np.random.randn(n_samples, len(proto.eigenvalues))
        samples = proto.mean + z @ proto.components
        
        if add_residual_noise and proto.residual_variance > 0:
            noise_std = np.sqrt(proto.residual_variance / 784)
            samples += noise_std * np.random.randn(n_samples, 784)
        
        return samples
    
    def get_samples_before_task(self, current_task_classes: list[int]) -> int:
        """Get total samples seen before the current task."""
        return sum(
            proto.n_samples for class_id, proto in self.prototypes.items()
            if class_id not in current_task_classes
        )
    
    def get_all_seen_classes(self) -> list[int]:
        """Get list of all classes with stored prototypes."""
        return list(self.prototypes.keys())


# =============================================================================
# BCE Training utilities
# =============================================================================

def train_epoch_bce(model, dataloader, optimizer, device, num_classes=10):
    """Train for one epoch with BCE loss."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert to one-hot for BCE
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        # Scale by num_classes to match CE gradient magnitude (BCE averages over batch × classes)
        loss = F.binary_cross_entropy_with_logits(logits, y_onehot) * num_classes
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_bce_with_functional_reg(
    model, 
    dataloader, 
    optimizer, 
    device,
    num_classes: int,
    prototype_store: PrototypeStore,
    current_task_classes: list[int],
    stored_probs: dict[int, torch.Tensor],  # class_id -> (n_samples, num_classes) probs
    stored_samples: dict[int, torch.Tensor],  # class_id -> (n_samples, 784) samples
    classes_seen_at_capture: dict[int, set[int]],  # class_id -> set of classes seen when captured
    reg_weight: float = 1.0,
    use_bayesian_weight: bool = True,
    samples_in_task: int = 0,
):
    """
    Train for one epoch with BCE + functional regularization.
    
    For regularization targets:
    - Classes that were seen when probs were captured: use captured sigmoid probs
    - Classes that were unseen at capture time: use 0 as target
    """
    model.train()
    total_loss = 0
    total_reg_loss = 0
    correct = 0
    total = 0
    
    # Compute Bayesian weight
    samples_before = prototype_store.get_samples_before_task(current_task_classes)
    if use_bayesian_weight and samples_before > 0:
        bayesian_weight = samples_before / (samples_before + samples_in_task)
    else:
        bayesian_weight = 1.0
    
    effective_reg_weight = reg_weight * bayesian_weight
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        # Scale by num_classes to match CE gradient magnitude (BCE averages over batch × classes)
        bce_loss = F.binary_cross_entropy_with_logits(logits, y_onehot) * num_classes
        
        # Functional regularization loss
        reg_loss = torch.tensor(0.0, device=device)
        if stored_probs and effective_reg_weight > 0:
            for class_id, captured_probs in stored_probs.items():
                if class_id in current_task_classes:
                    continue  # Don't regularize current task classes
                
                samples = stored_samples[class_id]
                current_logits = model(samples)
                current_probs = torch.sigmoid(current_logits)
                
                # Build target: captured probs for seen classes, 0 for unseen
                seen_classes = classes_seen_at_capture[class_id]
                target_probs = torch.zeros_like(current_probs)
                
                for c in range(num_classes):
                    if c in seen_classes:
                        target_probs[:, c] = captured_probs[:, c]
                    else:
                        target_probs[:, c] = 0.0  # Unseen classes should be 0
                
                # BCE loss for regularization
                # Use BCE on probs (not logits) since we have prob targets
                # Scale by num_classes to match training loss magnitude
                bce_reg = F.binary_cross_entropy(
                    current_probs, target_probs, reduction='mean'
                ) * num_classes
                reg_loss = reg_loss + bce_reg
            
            reg_loss = effective_reg_weight * reg_loss
        
        loss = bce_loss + reg_loss
        loss.backward()
        optimizer.step()
        
        total_loss += bce_loss.item() * x.size(0)
        total_reg_loss += reg_loss.item() * x.size(0) if reg_loss.item() > 0 else 0
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, total_reg_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model accuracy using argmax."""
    model.eval()
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return correct / total if total > 0 else 0


@torch.no_grad()
def evaluate_multihead(model, dataloader, device, classes: list[int]):
    """Evaluate task-aware (multi-head) accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        logits_task = logits.index_select(dim=1, index=classes_t)
        pred_local = logits_task.argmax(dim=1)
        pred_label = classes_t[pred_local]
        
        correct += (pred_label == y).sum().item()
        total += x.size(0)
    
    return correct / total if total > 0 else 0


def evaluate_all_tasks(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate on all tasks (single-head)."""
    return [evaluate(model, DataLoader(task.test, batch_size=batch_size, shuffle=False), device) 
            for task in tasks]


def evaluate_all_tasks_multihead(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate multi-head (task-aware oracle) accuracy on all tasks."""
    return [
        evaluate_multihead(
            model,
            DataLoader(task.test, batch_size=batch_size, shuffle=False),
            device,
            task.classes,
        )
        for task in tasks
    ]


@torch.no_grad()
def capture_output_probs_sigmoid(model, samples: torch.Tensor, device) -> torch.Tensor:
    """Capture model output probabilities (sigmoid) on given samples."""
    model.eval()
    samples = samples.to(device)
    logits = model(samples)
    probs = torch.sigmoid(logits)
    return probs


# =============================================================================
# Continual Learning Methods
# =============================================================================

@dataclass
class ContinualResult:
    """Results from a continual learning run."""
    task_accs_history: list
    task_accs_history_multihead: list
    final_task_accs: list
    final_avg_acc: float
    final_task_accs_multihead: list
    final_avg_acc_multihead: float
    method_name: str


def train_continual_bce_baseline(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    num_classes: int = 10,
    verbose: bool = True,
) -> ContinualResult:
    """Train continually with BCE without functional regularization (baseline)."""
    method_name = "BCE (no reg)"
    
    model = SimpleMLP(num_classes=num_classes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training BCE baseline...")
        
        for epoch in range(epochs_per_task):
            train_epoch_bce(model, train_loader, optimizer, device, num_classes)
        
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → Single-head: {accs_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        method_name=method_name,
    )


def train_continual_bce_with_prototypes(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    num_classes: int = 10,
    n_components: int = 10,
    n_prototype_samples: int = 100,
    reg_weight: float = 1.0,
    use_bayesian_weight: bool = True,
    add_residual_noise: bool = False,
    verbose: bool = True,
) -> tuple[ContinualResult, PrototypeStore]:
    """
    Train continually with BCE + prototype-based functional regularization.
    
    Key difference from CE version:
    - Uses BCE loss for training
    - For regularization targets on prototype samples:
      - Seen classes (at capture time): use captured sigmoid probs
      - Unseen classes: use 0 as target
    """
    method_name = f"BCE Proto-Reg (K={n_components}, N={n_prototype_samples})"
    
    model = SimpleMLP(num_classes=num_classes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    prototype_store = PrototypeStore(n_components=n_components)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    # Storage for regularization
    stored_samples = {}  # class_id -> tensor of generated samples
    stored_probs = {}  # class_id -> tensor of captured probs
    classes_seen_at_capture = {}  # class_id -> set of classes that were seen when probs captured
    
    # Track all seen classes
    all_seen_classes = set()
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training BCE with prototype regularization...")
        
        samples_in_task = len(task.train)
        
        # Train on current task with functional regularization
        for epoch in range(epochs_per_task):
            if task_idx == 0 or len(stored_probs) == 0:
                # First task or no prototypes yet - just BCE
                train_epoch_bce(model, train_loader, optimizer, device, num_classes)
            else:
                # Use functional regularization
                train_epoch_bce_with_functional_reg(
                    model, train_loader, optimizer, device,
                    num_classes, prototype_store, task.classes,
                    stored_probs, stored_samples, classes_seen_at_capture,
                    reg_weight=reg_weight,
                    use_bayesian_weight=use_bayesian_weight,
                    samples_in_task=samples_in_task,
                )
        
        # Update seen classes with current task
        all_seen_classes.update(task.classes)
        
        # After training: compute prototypes for current task classes
        train_data_full = get_mnist(train=True)
        for class_id in task.classes:
            class_samples = get_class_samples(train_data_full, class_id)
            prototype_store.compute_and_store(class_id, class_samples)
            
            if verbose:
                proto = prototype_store.prototypes[class_id]
                explained = proto.eigenvalues.sum()
                total_var = explained + proto.residual_variance
                pct = 100 * explained / total_var if total_var > 0 else 0
                print(f"    Class {class_id}: {proto.n_samples} samples, "
                      f"{n_components} components explain {pct:.1f}% variance")
        
        # Generate samples and capture current probs for ALL seen classes
        # Also record which classes were seen at the time of capture
        for class_id in prototype_store.get_all_seen_classes():
            gen_samples = prototype_store.generate_samples(
                class_id, n_prototype_samples, add_residual_noise=add_residual_noise
            )
            samples_tensor = torch.tensor(gen_samples, dtype=torch.float32)
            stored_samples[class_id] = samples_tensor.to(device)
            stored_probs[class_id] = capture_output_probs_sigmoid(model, samples_tensor, device)
            classes_seen_at_capture[class_id] = all_seen_classes.copy()
        
        if verbose:
            print(f"    Captured probs for classes {list(stored_probs.keys())}, "
                  f"seen classes: {sorted(all_seen_classes)}")
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → Single-head: {accs_str}")
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        task_accs_history_multihead=task_accs_history_multihead,
        final_task_accs=task_accs_history[-1],
        final_avg_acc=np.mean(task_accs_history[-1]),
        final_task_accs_multihead=task_accs_history_multihead[-1],
        final_avg_acc_multihead=np.mean(task_accs_history_multihead[-1]),
        method_name=method_name,
    ), prototype_store


def train_joint_bce(tasks, device, lr: float, epochs: int, batch_size: int, 
                    num_classes: int = 10) -> ContinualResult:
    """Train jointly on all tasks with BCE (upper bound)."""
    method_name = "Joint BCE"
    
    model = SimpleMLP(num_classes=num_classes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=method_name):
        train_epoch_bce(model, train_loader, optimizer, device, num_classes)
    
    task_accs = evaluate_all_tasks(model, tasks, device)
    task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device)
    
    return ContinualResult(
        task_accs_history=[task_accs],
        task_accs_history_multihead=[task_accs_multi],
        final_task_accs=task_accs,
        final_avg_acc=np.mean(task_accs),
        final_task_accs_multihead=task_accs_multi,
        final_avg_acc_multihead=np.mean(task_accs_multi),
        method_name=method_name,
    )


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(results: dict, tasks, output_dir: Path, num_seeds: int):
    """Create main results visualization."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    methods = list(results.keys())
    colors = plt.cm.Set2(np.arange(len(methods)))
    color_map = {m: colors[i] for i, m in enumerate(methods)}
    
    # Plot 1: Final task accuracies (single-head)
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.8 / len(methods)
    
    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        r = results[method]
        ax.bar(x + offset, [a*100 for a in r['final']], width,
               label=f"{method} ({r['avg']*100:.1f}%)", 
               color=color_map[method], alpha=0.8)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Final task accuracies (multi-head)
    ax = axes[0, 1]
    
    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        r = results[method]
        ax.bar(x + offset, [a*100 for a in r['final_multi']], width,
               label=f"{method} ({r['avg_multi']*100:.1f}%)", 
               color=color_map[method], alpha=0.8)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Summary comparison
    ax = axes[0, 2]
    method_names = list(methods)
    avgs_single = [results[m]['avg']*100 for m in methods]
    avgs_multi = [results[m]['avg_multi']*100 for m in methods]
    stds_single = [results[m].get('avg_std', 0)*100 for m in methods]
    stds_multi = [results[m].get('avg_multi_std', 0)*100 for m in methods]
    bar_colors = [color_map[m] for m in methods]
    
    x_m = np.arange(len(methods))
    ax.bar(x_m - 0.2, avgs_single, 0.35, yerr=stds_single, capsize=3,
           color=bar_colors, alpha=0.5, label='Single-head', hatch='///')
    bars = ax.bar(x_m + 0.2, avgs_multi, 0.35, yerr=stds_multi, capsize=3,
                  color=bar_colors, alpha=0.9, label='Multi-head')
    
    ax.set_xticks(x_m)
    ax.set_xticklabels(method_names, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'Summary (mean ± std over {num_seeds} seeds)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avgs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=7)
    
    # Plot 4: Forgetting curves - Baseline
    ax = axes[1, 0]
    task_colors = plt.cm.tab10(np.arange(5))
    
    baseline_key = 'BCE Baseline'
    if baseline_key in results and 'history' in results[baseline_key]:
        history = results[baseline_key]['history']
        for task_idx in range(5):
            x_vals = list(range(task_idx + 1, 6))
            accs = [history[after_task][task_idx] 
                    for after_task in range(task_idx, 5)]
            ax.plot(x_vals, [a*100 for a in accs], 'o-', color=task_colors[task_idx],
                    label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Curves: BCE Baseline')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting curves - BCE Proto-Reg
    ax = axes[1, 1]
    
    proto_key = None
    for k in results.keys():
        if 'BCE Proto-Reg' in k:
            proto_key = k
            break
    
    if proto_key and 'history' in results[proto_key]:
        history = results[proto_key]['history']
        for task_idx in range(5):
            x_vals = list(range(task_idx + 1, 6))
            accs = [history[after_task][task_idx] 
                    for after_task in range(task_idx, 5)]
            ax.plot(x_vals, [a*100 for a in accs], 's-', color=task_colors[task_idx],
                    label=f'T{task_idx+1}', linewidth=2, markersize=6)
    
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'Forgetting Curves: {proto_key or "BCE Proto-Reg"}')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Forgetting comparison
    ax = axes[1, 2]
    
    forgetting_single = []
    forgetting_multi = []
    
    for method in methods:
        if 'history' in results[method]:
            history = results[method]['history']
            history_multi = results[method]['history_multi']
            
            forget = []
            forget_multi = []
            for task_idx in range(5):
                if task_idx < len(history):
                    peak = history[task_idx][task_idx]
                    final = history[-1][task_idx]
                    forget.append(peak - final)
                    
                    peak_m = history_multi[task_idx][task_idx]
                    final_m = history_multi[-1][task_idx]
                    forget_multi.append(peak_m - final_m)
            
            forgetting_single.append(np.mean(forget) * 100)
            forgetting_multi.append(np.mean(forget_multi) * 100)
        else:
            forgetting_single.append(0)
            forgetting_multi.append(0)
    
    x_f = np.arange(len(methods))
    bar_colors_f = [color_map[m] for m in methods]
    
    ax.bar(x_f - 0.2, forgetting_single, 0.35, 
           color=bar_colors_f, alpha=0.5, label='Single-head', hatch='///')
    ax.bar(x_f + 0.2, forgetting_multi, 0.35,
           color=bar_colors_f, alpha=0.9, label='Multi-head')
    
    ax.set_xticks(x_f)
    ax.set_xticklabels(methods, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Average Forgetting (%)')
    ax.set_title('Forgetting: Peak - Final Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_results.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


def visualize_generated_samples(prototype_store: PrototypeStore, output_dir: Path, 
                                 mnist_mean: float = 0.1307, mnist_std: float = 0.3081):
    """Visualize generated samples vs real samples for each class."""
    experiment_basename = Path(__file__).stem
    
    train_data = get_mnist(train=True)
    
    n_classes = len(prototype_store.prototypes)
    fig, axes = plt.subplots(n_classes, 6, figsize=(12, 2 * n_classes))
    
    if n_classes == 1:
        axes = [axes]
    
    for idx, class_id in enumerate(sorted(prototype_store.prototypes.keys())):
        # Get real samples
        real_samples = get_class_samples(train_data, class_id)[:3]
        
        # Generate samples
        gen_samples = prototype_store.generate_samples(class_id, 3)
        
        # Denormalize for visualization
        real_imgs = real_samples * mnist_std + mnist_mean
        gen_imgs = gen_samples * mnist_std + mnist_mean
        
        for j in range(3):
            # Real samples
            ax = axes[idx][j]
            ax.imshow(real_imgs[j].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if j == 0:
                ax.set_ylabel(f'Class {class_id}', fontsize=10)
            if idx == 0:
                ax.set_title(f'Real {j+1}', fontsize=9)
            
            # Generated samples
            ax = axes[idx][j + 3]
            ax.imshow(np.clip(gen_imgs[j].reshape(28, 28), 0, 1), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if idx == 0:
                ax.set_title(f'Gen {j+1}', fontsize=9)
    
    plt.suptitle(f'Real vs Generated Samples (K={prototype_store.n_components} components)', 
                 fontsize=12, y=1.02)
    plt.tight_layout()
    
    plot_path = output_dir / f'{experiment_basename}_generated_samples.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete BCE prototype functional regularization experiment."""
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
            tags=['bce_prototype_functional_reg', 'splitmnist'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
                'num_seeds': config.num_seeds,
                'n_components': config.n_components,
                'n_prototype_samples': config.n_prototype_samples,
                'reg_weight_base': config.reg_weight_base,
                'use_bayesian_weight': config.use_bayesian_weight,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    print("\n" + "="*70)
    print("BCE PROTOTYPE FUNCTIONAL REGULARIZATION EXPERIMENT")
    print("="*70)
    print("\nKey idea: Use BCE loss and regularize old samples to output 0")
    print("for classes that were unseen when targets were captured.")
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=config.num_tasks)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    total_epochs_joint = config.epochs_per_task * config.num_tasks
    
    # Results storage
    all_results = {
        'BCE Baseline': [],
        f'BCE Proto-Reg (K={config.n_components})': [],
        'Joint BCE': [],
    }
    
    prototype_store_final = None
    
    for seed in range(config.num_seeds):
        print(f"\n{'#'*70}")
        print(f"# SEED {seed + 1}/{config.num_seeds}")
        print(f"{'#'*70}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        tasks = create_tasks(config.num_tasks)
        
        # =====================================================================
        # BCE Baseline (no regularization)
        # =====================================================================
        print("\n" + "="*60)
        print("BCE BASELINE (NO REGULARIZATION)")
        print("="*60)
        
        result = train_continual_bce_baseline(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, num_classes=config.num_classes, verbose=True
        )
        all_results['BCE Baseline'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        # =====================================================================
        # BCE Prototype-based functional regularization
        # =====================================================================
        print("\n" + "="*60)
        print(f"BCE PROTOTYPE FUNCTIONAL REGULARIZATION (K={config.n_components}, N={config.n_prototype_samples})")
        print("="*60)
        
        result, prototype_store = train_continual_bce_with_prototypes(
            tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
            batch_size=config.batch_size, num_classes=config.num_classes,
            n_components=config.n_components,
            n_prototype_samples=config.n_prototype_samples,
            reg_weight=config.reg_weight_base,
            use_bayesian_weight=config.use_bayesian_weight,
            add_residual_noise=config.add_residual_noise,
            verbose=True
        )
        all_results[f'BCE Proto-Reg (K={config.n_components})'].append({
            'history': result.task_accs_history,
            'history_multi': result.task_accs_history_multihead,
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
        
        if seed == config.num_seeds - 1:
            prototype_store_final = prototype_store
        
        # =====================================================================
        # Joint BCE training (upper bound)
        # =====================================================================
        print("\n" + "="*60)
        print("JOINT BCE TRAINING")
        print("="*60)
        
        result = train_joint_bce(tasks, device, lr=config.lr, epochs=total_epochs_joint,
                                  batch_size=config.batch_size, num_classes=config.num_classes)
        print(f"  Final avg accuracy: {result.final_avg_acc*100:.1f}%")
        all_results['Joint BCE'].append({
            'final': result.final_task_accs,
            'final_multi': result.final_task_accs_multihead,
            'avg': result.final_avg_acc,
            'avg_multi': result.final_avg_acc_multihead,
        })
    
    # =========================================================================
    # Aggregate results
    # =========================================================================
    
    results = {}
    for method, runs in all_results.items():
        avgs = [r['avg'] for r in runs]
        avgs_multi = [r['avg_multi'] for r in runs]
        results[method] = {
            'avg': np.mean(avgs),
            'avg_std': np.std(avgs),
            'avg_multi': np.mean(avgs_multi),
            'avg_multi_std': np.std(avgs_multi),
            'final': runs[-1]['final'],
            'final_multi': runs[-1]['final_multi'],
        }
        if 'history' in runs[-1]:
            results[method]['history'] = runs[-1]['history']
            results[method]['history_multi'] = runs[-1]['history_multi']
    
    # =========================================================================
    # Visualization
    # =========================================================================
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    plot_paths = {}
    
    # Main results
    plot_paths['results'] = visualize_results(results, tasks, config.output_dir, config.num_seeds)
    
    # Generated samples visualization
    if prototype_store_final:
        plot_paths['generated_samples'] = visualize_generated_samples(
            prototype_store_final, config.output_dir
        )
    
    # Upload to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    print("\n" + "="*70)
    print(f"SUMMARY (mean ± std over {config.num_seeds} seeds)")
    print("="*70)
    
    print("\nSingle-head evaluation:")
    print(f"{'Method':<35} {'Avg Acc':<20}")
    print("-"*55)
    for method in results.keys():
        r = results[method]
        acc_str = f"{r['avg']*100:.1f} ± {r['avg_std']*100:.1f}%"
        print(f"{method:<35} {acc_str:<20}")
    
    print("\nMulti-head evaluation:")
    print(f"{'Method':<35} {'Avg Acc':<20}")
    print("-"*55)
    for method in results.keys():
        r = results[method]
        acc_str = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
        print(f"{method:<35} {acc_str:<20}")
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

