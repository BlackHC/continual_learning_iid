"""
Prototype-Based Functional Regularization - Ablations

Additional ablations for the prototype functional regularization experiment:
1. With vs without residual noise in generated samples
2. Real sample replay: holding back 10, 50, 100 samples per class vs prototype-generated

This helps understand:
- Does the residual noise help or hurt the regularization?
- How does prototype-based generation compare to storing real samples?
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
    """Configuration for the prototype functional regularization experiment."""
    # Training
    epochs_per_task: int = 2
    batch_size: int = 128
    lr: float = 0.01
    num_tasks: int = 5
    num_seeds: int = 3
    
    # Model
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    
    # Prototype settings
    n_components: int = 10  # Number of principal components per class
    n_prototype_samples: int = 100  # Number of samples to generate per class
    reg_weight_base: float = 1.0  # Base weight for functional regularization
    use_bayesian_weight: bool = True  # Weight reg by evidence ratio
    
    # Ablations
    run_ablation_samples: bool = False  # Test different n_prototype_samples (skip - already done)
    ablation_sample_counts: list = field(default_factory=lambda: [10, 50, 100, 200, 500])
    run_ablation_noise: bool = True  # Test with vs without residual noise
    run_ablation_real_samples: bool = True  # Test holding back real samples
    real_sample_counts: list = field(default_factory=lambda: [10, 50, 100])
    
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
        # Use SVD for numerical stability: X = U S V^T
        # Covariance = X^T X / (n-1) = V S^2 V^T / (n-1)
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        
        # Eigenvalues from singular values
        eigenvalues = (S ** 2) / (n_samples - 1)
        
        # Take top K components
        k = min(self.n_components, len(eigenvalues))
        top_eigenvalues = eigenvalues[:k]
        top_eigenvectors = Vt[:k, :]  # Shape: (k, 784)
        
        # Scale eigenvectors by 1/sqrt(eigenvalue) so we can sample from N(0, I)
        # To generate: x = mean + components.T @ z where z ~ N(0, I)
        # This gives Cov(x) = components.T @ I @ components = V * (1/lambda) * V^T * lambda = correct
        # Actually we want: x = mean + (V * sqrt(lambda)).T @ z
        # So components = V * sqrt(lambda), and we store V / sqrt(lambda) for the transform
        # Wait, let me think again:
        # Original: x ~ N(mean, V * diag(lambda) * V^T)
        # To sample: x = mean + V @ (sqrt(lambda) * z) where z ~ N(0, I)
        # So we store: components = V * sqrt(lambda)  (as row vectors)
        # Then: x = mean + components.T @ z = mean + (sqrt(lambda) * V).T @ z
        
        # Actually cleaner: store V and eigenvalues separately, scale during generation
        # For simplicity, store components = sqrt(eigenvalue) * eigenvector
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
                         add_residual_noise: bool = True) -> np.ndarray:
        """
        Generate samples for a class using stored prototype.
        
        Args:
            class_id: The class to generate samples for
            n_samples: Number of samples to generate
            add_residual_noise: Whether to add isotropic noise for residual variance
            
        Returns:
            (n_samples, 784) array of generated samples
        """
        proto = self.prototypes[class_id]
        
        # Sample coefficients from N(0, I)
        z = np.random.randn(n_samples, len(proto.eigenvalues))
        
        # Generate: x = mean + z @ components
        samples = proto.mean + z @ proto.components
        
        # Add residual noise (isotropic)
        if add_residual_noise and proto.residual_variance > 0:
            # Spread residual variance across all dimensions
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
# Training utilities
# =============================================================================

def train_epoch_ce(model, dataloader, optimizer, device):
    """Train for one epoch with CrossEntropy loss."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_with_functional_reg(
    model, 
    dataloader, 
    optimizer, 
    device,
    prototype_store: PrototypeStore,
    current_task_classes: list[int],
    stored_probs: dict[int, torch.Tensor],  # class_id -> (n_samples, 10) probs
    stored_samples: dict[int, torch.Tensor],  # class_id -> (n_samples, 784) samples
    reg_weight: float = 1.0,
    use_bayesian_weight: bool = True,
    samples_in_task: int = 0,
):
    """
    Train for one epoch with CrossEntropy + functional regularization.
    
    The functional regularization encourages the model to maintain similar
    output probabilities on generated prototype samples.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    total_reg_loss = 0
    correct = 0
    total = 0
    
    # Compute Bayesian weight: samples_before / (samples_before + samples_in_task)
    samples_before = prototype_store.get_samples_before_task(current_task_classes)
    if use_bayesian_weight and samples_before > 0:
        bayesian_weight = samples_before / (samples_before + samples_in_task)
    else:
        bayesian_weight = 1.0
    
    effective_reg_weight = reg_weight * bayesian_weight
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        ce_loss = criterion(logits, y)
        
        # Functional regularization loss
        reg_loss = torch.tensor(0.0, device=device)
        if stored_probs and effective_reg_weight > 0:
            for class_id, target_probs in stored_probs.items():
                if class_id in current_task_classes:
                    continue  # Don't regularize current task classes
                
                samples = stored_samples[class_id]
                current_logits = model(samples)
                current_probs = F.softmax(current_logits, dim=-1)
                
                # KL divergence: D_KL(target || current)
                # Use log probs for numerical stability
                target_log_probs = torch.log(target_probs + 1e-10)
                current_log_probs = F.log_softmax(current_logits, dim=-1)
                
                # KL = sum(target * (log(target) - log(current)))
                kl_div = F.kl_div(current_log_probs, target_probs, reduction='batchmean')
                reg_loss = reg_loss + kl_div
            
            reg_loss = effective_reg_weight * reg_loss
        
        loss = ce_loss + reg_loss
        loss.backward()
        optimizer.step()
        
        total_loss += ce_loss.item() * x.size(0)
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
def capture_output_probs(model, samples: torch.Tensor, device) -> torch.Tensor:
    """Capture model output probabilities on given samples."""
    model.eval()
    samples = samples.to(device)
    logits = model(samples)
    probs = F.softmax(logits, dim=-1)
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


def train_continual_baseline(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    verbose: bool = True,
) -> ContinualResult:
    """Train continually without functional regularization (baseline)."""
    method_name = "CE (no reg)"
    
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training baseline...")
        
        for epoch in range(epochs_per_task):
            train_epoch_ce(model, train_loader, optimizer, device)
        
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


def train_continual_with_prototypes(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    n_components: int = 10,
    n_prototype_samples: int = 100,
    reg_weight: float = 1.0,
    use_bayesian_weight: bool = True,
    add_residual_noise: bool = True,
    verbose: bool = True,
) -> tuple[ContinualResult, PrototypeStore]:
    """
    Train continually with prototype-based functional regularization.
    
    After each task:
    - Compute eigenspace for each class in the task
    - Generate samples and capture output probabilities
    
    Before each task (starting from task 2):
    - Generate prototype samples for all previously seen classes
    - Add functional regularization to preserve output distributions
    """
    noise_str = "+noise" if add_residual_noise else "-noise"
    method_name = f"Proto-Reg (K={n_components}, N={n_prototype_samples}, {noise_str})"
    
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    prototype_store = PrototypeStore(n_components=n_components)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    # Will store: class_id -> (samples tensor, probs tensor)
    stored_samples = {}
    stored_probs = {}
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training with prototype regularization...")
        
        # Count samples in this task
        samples_in_task = len(task.train)
        
        # Train on current task with functional regularization
        for epoch in range(epochs_per_task):
            if task_idx == 0 or len(stored_probs) == 0:
                # First task or no prototypes yet - just CE
                train_epoch_ce(model, train_loader, optimizer, device)
            else:
                # Use functional regularization
                train_epoch_with_functional_reg(
                    model, train_loader, optimizer, device,
                    prototype_store, task.classes,
                    stored_probs, stored_samples,
                    reg_weight=reg_weight,
                    use_bayesian_weight=use_bayesian_weight,
                    samples_in_task=samples_in_task,
                )
        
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
        # (This will be used as regularization target in next task)
        for class_id in prototype_store.get_all_seen_classes():
            gen_samples = prototype_store.generate_samples(
                class_id, n_prototype_samples, add_residual_noise=add_residual_noise
            )
            samples_tensor = torch.tensor(gen_samples, dtype=torch.float32)
            stored_samples[class_id] = samples_tensor.to(device)
            stored_probs[class_id] = capture_output_probs(model, samples_tensor, device)
        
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


class RealSampleStore:
    """Stores held-back real samples for each class."""
    
    def __init__(self, n_samples_per_class: int = 50):
        self.n_samples_per_class = n_samples_per_class
        self.samples: dict[int, np.ndarray] = {}  # class_id -> (n_samples, 784)
        self.total_samples: int = 0
    
    def store_samples(self, class_id: int, all_class_samples: np.ndarray):
        """Store random subset of samples for a class."""
        # Randomly select n_samples_per_class samples
        n_available = len(all_class_samples)
        n_to_store = min(self.n_samples_per_class, n_available)
        
        indices = np.random.choice(n_available, n_to_store, replace=False)
        self.samples[class_id] = all_class_samples[indices].copy()
        self.total_samples += n_to_store
    
    def get_samples(self, class_id: int) -> np.ndarray:
        """Get stored samples for a class."""
        return self.samples.get(class_id, np.array([]))
    
    def get_samples_before_task(self, current_task_classes: list[int]) -> int:
        """Get total samples seen before the current task."""
        return sum(
            len(samples) for class_id, samples in self.samples.items()
            if class_id not in current_task_classes
        )
    
    def get_all_seen_classes(self) -> list[int]:
        """Get list of all classes with stored samples."""
        return list(self.samples.keys())


def train_continual_with_real_samples(
    tasks,
    device,
    lr: float,
    epochs_per_task: int,
    batch_size: int,
    n_samples_per_class: int = 50,
    reg_weight: float = 1.0,
    use_bayesian_weight: bool = True,
    verbose: bool = True,
) -> tuple[ContinualResult, RealSampleStore]:
    """
    Train continually with real sample replay (held-back samples).
    
    Instead of generating prototype samples, we hold back real samples
    from each class and use them for functional regularization.
    """
    method_name = f"Real-Replay (N={n_samples_per_class})"
    
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    sample_store = RealSampleStore(n_samples_per_class=n_samples_per_class)
    
    task_accs_history = []
    task_accs_history_multihead = []
    
    stored_samples = {}
    stored_probs = {}
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        if verbose:
            print(f"  Task {task_idx + 1}: Training with real sample replay...")
        
        samples_in_task = len(task.train)
        
        # Train on current task with functional regularization
        for epoch in range(epochs_per_task):
            if task_idx == 0 or len(stored_probs) == 0:
                train_epoch_ce(model, train_loader, optimizer, device)
            else:
                # Use functional regularization (reuse the same training function)
                # We create a dummy prototype store just for the weight calculation
                class DummyStore:
                    def get_samples_before_task(self, classes):
                        return sample_store.get_samples_before_task(classes)
                
                train_epoch_with_functional_reg(
                    model, train_loader, optimizer, device,
                    DummyStore(), task.classes,
                    stored_probs, stored_samples,
                    reg_weight=reg_weight,
                    use_bayesian_weight=use_bayesian_weight,
                    samples_in_task=samples_in_task,
                )
        
        # After training: store real samples for current task classes
        train_data_full = get_mnist(train=True)
        for class_id in task.classes:
            class_samples = get_class_samples(train_data_full, class_id)
            sample_store.store_samples(class_id, class_samples)
            
            if verbose:
                n_stored = len(sample_store.samples[class_id])
                print(f"    Class {class_id}: stored {n_stored} real samples")
        
        # Capture current probs for ALL seen classes
        for class_id in sample_store.get_all_seen_classes():
            real_samples = sample_store.get_samples(class_id)
            samples_tensor = torch.tensor(real_samples, dtype=torch.float32)
            stored_samples[class_id] = samples_tensor.to(device)
            stored_probs[class_id] = capture_output_probs(model, samples_tensor, device)
        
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
    ), sample_store


def train_joint(tasks, device, lr: float, epochs: int, batch_size: int) -> ContinualResult:
    """Train jointly on all tasks (upper bound)."""
    method_name = "Joint CE"
    
    model = SimpleMLP().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc=method_name):
        train_epoch_ce(model, train_loader, optimizer, device)
    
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


def visualize_eigenvalue_spectrum(prototype_store: PrototypeStore, output_dir: Path):
    """Visualize eigenvalue spectrum and explained variance per class."""
    experiment_basename = Path(__file__).stem
    
    n_classes = len(prototype_store.prototypes)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = plt.cm.tab10(np.arange(n_classes))
    
    # Plot 1: Eigenvalue spectrum
    ax = axes[0]
    for idx, class_id in enumerate(sorted(prototype_store.prototypes.keys())):
        proto = prototype_store.prototypes[class_id]
        ax.semilogy(range(1, len(proto.eigenvalues) + 1), proto.eigenvalues, 
                    'o-', color=colors[idx], label=f'Class {class_id}', markersize=4)
    
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Eigenvalue (log scale)')
    ax.set_title('Eigenvalue Spectrum by Class')
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Explained variance
    ax = axes[1]
    class_ids = sorted(prototype_store.prototypes.keys())
    explained_pcts = []
    residual_pcts = []
    
    for class_id in class_ids:
        proto = prototype_store.prototypes[class_id]
        explained = proto.eigenvalues.sum()
        total = explained + proto.residual_variance
        explained_pcts.append(100 * explained / total)
        residual_pcts.append(100 * proto.residual_variance / total)
    
    x = np.arange(len(class_ids))
    ax.bar(x, explained_pcts, label=f'Explained ({prototype_store.n_components} components)', 
           color='steelblue', alpha=0.8)
    ax.bar(x, residual_pcts, bottom=explained_pcts, label='Residual', 
           color='lightcoral', alpha=0.8)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Variance (%)')
    ax.set_title('Variance Explained by Principal Components')
    ax.set_xticks(x)
    ax.set_xticklabels(class_ids)
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    plot_path = output_dir / f'{experiment_basename}_eigenvalue_analysis.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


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
    
    baseline_key = 'Baseline (no reg)'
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
    ax.set_title('Forgetting Curves: Baseline (no reg)')
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 6))
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting curves - Proto-Reg
    ax = axes[1, 1]
    
    proto_key = None
    for k in results.keys():
        if 'Proto-Reg' in k:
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
    ax.set_title(f'Forgetting Curves: {proto_key or "Proto-Reg"}')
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


def visualize_ablation_samples(ablation_results: dict, output_dir: Path):
    """Visualize ablation over number of prototype samples."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sample_counts = sorted(ablation_results.keys())
    avgs_single = [ablation_results[n]['avg']*100 for n in sample_counts]
    stds_single = [ablation_results[n]['avg_std']*100 for n in sample_counts]
    avgs_multi = [ablation_results[n]['avg_multi']*100 for n in sample_counts]
    stds_multi = [ablation_results[n]['avg_multi_std']*100 for n in sample_counts]
    
    # Plot 1: Single-head accuracy vs n_samples
    ax = axes[0]
    ax.errorbar(sample_counts, avgs_single, yerr=stds_single, marker='o', 
                capsize=5, linewidth=2, markersize=8, color='steelblue')
    ax.set_xlabel('Number of Prototype Samples per Class')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Single-head Accuracy vs Prototype Samples')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Multi-head accuracy vs n_samples
    ax = axes[1]
    ax.errorbar(sample_counts, avgs_multi, yerr=stds_multi, marker='s', 
                capsize=5, linewidth=2, markersize=8, color='coral')
    ax.set_xlabel('Number of Prototype Samples per Class')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Multi-head Accuracy vs Prototype Samples')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_ablation_samples.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


# =============================================================================
# Main Experiment
# =============================================================================

def visualize_ablation_comparison(ablation_results: dict, output_dir: Path, title: str, filename: str):
    """Visualize comparison ablation results."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    methods = list(ablation_results.keys())
    avgs_single = [ablation_results[m]['avg']*100 for m in methods]
    stds_single = [ablation_results[m]['avg_std']*100 for m in methods]
    avgs_multi = [ablation_results[m]['avg_multi']*100 for m in methods]
    stds_multi = [ablation_results[m]['avg_multi_std']*100 for m in methods]
    
    colors = plt.cm.Set2(np.arange(len(methods)))
    
    # Plot 1: Single-head
    ax = axes[0]
    x = np.arange(len(methods))
    bars = ax.bar(x, avgs_single, yerr=stds_single, capsize=5, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'{title} - Single-head')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avgs_single):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Multi-head
    ax = axes[1]
    bars = ax.bar(x, avgs_multi, yerr=stds_multi, capsize=5, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'{title} - Multi-head')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avgs_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_{filename}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return plot_path


def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run prototype ablation experiments."""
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
            tags=['prototype_ablations', 'splitmnist'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
                'num_seeds': config.num_seeds,
                'n_components': config.n_components,
                'n_prototype_samples': config.n_prototype_samples,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    print("\n" + "="*70)
    print("PROTOTYPE ABLATIONS EXPERIMENT")
    print("="*70)
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=config.num_tasks)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    plot_paths = {}
    all_ablation_results = {}
    
    # =========================================================================
    # Ablation 1: With vs without residual noise
    # =========================================================================
    
    if config.run_ablation_noise:
        print("\n" + "="*70)
        print("ABLATION 1: WITH VS WITHOUT RESIDUAL NOISE")
        print("="*70)
        
        noise_results = {}
        
        for add_noise in [True, False]:
            noise_label = "Proto +noise" if add_noise else "Proto -noise"
            print(f"\n--- Testing {noise_label} ---")
            
            runs = []
            for seed in range(config.num_seeds):
                torch.manual_seed(seed)
                np.random.seed(seed)
                tasks = create_tasks(config.num_tasks)
                
                result, _ = train_continual_with_prototypes(
                    tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
                    batch_size=config.batch_size,
                    n_components=config.n_components,
                    n_prototype_samples=config.n_prototype_samples,
                    reg_weight=config.reg_weight_base,
                    use_bayesian_weight=config.use_bayesian_weight,
                    add_residual_noise=add_noise,
                    verbose=(seed == 0)
                )
                runs.append({
                    'avg': result.final_avg_acc,
                    'avg_multi': result.final_avg_acc_multihead,
                })
            
            noise_results[noise_label] = {
                'avg': np.mean([r['avg'] for r in runs]),
                'avg_std': np.std([r['avg'] for r in runs]),
                'avg_multi': np.mean([r['avg_multi'] for r in runs]),
                'avg_multi_std': np.std([r['avg_multi'] for r in runs]),
            }
            print(f"  {noise_label}: single={noise_results[noise_label]['avg']*100:.1f}%, "
                  f"multi={noise_results[noise_label]['avg_multi']*100:.1f}%")
        
        all_ablation_results['noise'] = noise_results
        plot_paths['ablation_noise'] = visualize_ablation_comparison(
            noise_results, config.output_dir, 
            'Residual Noise Ablation', 'ablation_noise'
        )
    
    # =========================================================================
    # Ablation 2: Real sample replay vs prototype-generated
    # =========================================================================
    
    if config.run_ablation_real_samples:
        print("\n" + "="*70)
        print("ABLATION 2: REAL SAMPLE REPLAY VS PROTOTYPE-GENERATED")
        print("="*70)
        
        replay_results = {}
        
        # Test real sample replay with different sample counts
        for n_samples in config.real_sample_counts:
            label = f"Real N={n_samples}"
            print(f"\n--- Testing {label} ---")
            
            runs = []
            for seed in range(config.num_seeds):
                torch.manual_seed(seed)
                np.random.seed(seed)
                tasks = create_tasks(config.num_tasks)
                
                result, _ = train_continual_with_real_samples(
                    tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
                    batch_size=config.batch_size,
                    n_samples_per_class=n_samples,
                    reg_weight=config.reg_weight_base,
                    use_bayesian_weight=config.use_bayesian_weight,
                    verbose=(seed == 0)
                )
                runs.append({
                    'avg': result.final_avg_acc,
                    'avg_multi': result.final_avg_acc_multihead,
                })
            
            replay_results[label] = {
                'avg': np.mean([r['avg'] for r in runs]),
                'avg_std': np.std([r['avg'] for r in runs]),
                'avg_multi': np.mean([r['avg_multi'] for r in runs]),
                'avg_multi_std': np.std([r['avg_multi'] for r in runs]),
            }
            print(f"  {label}: single={replay_results[label]['avg']*100:.1f}%, "
                  f"multi={replay_results[label]['avg_multi']*100:.1f}%")
        
        # Also add prototype results for comparison
        for n_samples in config.real_sample_counts:
            label = f"Proto N={n_samples}"
            print(f"\n--- Testing {label} ---")
            
            runs = []
            for seed in range(config.num_seeds):
                torch.manual_seed(seed)
                np.random.seed(seed)
                tasks = create_tasks(config.num_tasks)
                
                result, _ = train_continual_with_prototypes(
                    tasks, device, lr=config.lr, epochs_per_task=config.epochs_per_task,
                    batch_size=config.batch_size,
                    n_components=config.n_components,
                    n_prototype_samples=n_samples,
                    reg_weight=config.reg_weight_base,
                    use_bayesian_weight=config.use_bayesian_weight,
                    add_residual_noise=True,
                    verbose=(seed == 0)
                )
                runs.append({
                    'avg': result.final_avg_acc,
                    'avg_multi': result.final_avg_acc_multihead,
                })
            
            replay_results[label] = {
                'avg': np.mean([r['avg'] for r in runs]),
                'avg_std': np.std([r['avg'] for r in runs]),
                'avg_multi': np.mean([r['avg_multi'] for r in runs]),
                'avg_multi_std': np.std([r['avg_multi'] for r in runs]),
            }
            print(f"  {label}: single={replay_results[label]['avg']*100:.1f}%, "
                  f"multi={replay_results[label]['avg_multi']*100:.1f}%")
        
        all_ablation_results['real_samples'] = replay_results
        plot_paths['ablation_real_samples'] = visualize_ablation_comparison(
            replay_results, config.output_dir, 
            'Real vs Prototype Samples', 'ablation_real_samples'
        )
    
    # =========================================================================
    # Upload to wandb
    # =========================================================================
    
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if 'noise' in all_ablation_results:
        print("\nNoise Ablation:")
        print(f"{'Method':<20} {'Single-head':<20} {'Multi-head':<20}")
        print("-"*60)
        for method, r in all_ablation_results['noise'].items():
            single_str = f"{r['avg']*100:.1f} ± {r['avg_std']*100:.1f}%"
            multi_str = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
            print(f"{method:<20} {single_str:<20} {multi_str:<20}")
    
    if 'real_samples' in all_ablation_results:
        print("\nReal vs Prototype Samples:")
        print(f"{'Method':<20} {'Single-head':<20} {'Multi-head':<20}")
        print("-"*60)
        for method, r in sorted(all_ablation_results['real_samples'].items()):
            single_str = f"{r['avg']*100:.1f} ± {r['avg_std']*100:.1f}%"
            multi_str = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
            print(f"{method:<20} {single_str:<20} {multi_str:<20}")
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return all_ablation_results


if __name__ == "__main__":
    ablation_results = run_experiment()

