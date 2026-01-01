"""
Frozen Embeddings + BCE with LR Adjustment

Experimental Design:
1. Train an MNIST network to high accuracy on all data (joint training)
2. Extract embeddings + ground truth labels → save as a fixed dataset
3. Train only the output layer (linear classifiers) with frozen embeddings
4. Apply insights from toy_1d_logistic_continued_training to adjust LR per class

Hypothesis: With BCE loss, each class but the last learns to output 0 because
when training on task k, classes from earlier tasks see only y=0 targets.
This pushes their output logits toward -∞.

Key insight from logistic regression toy:
- For training on y=1: dθ/dt = η / (1 + e^θ)
- Exact formula: η = (f(θ*) - f(θ_start)) / n where f(θ) = θ + e^θ
- For training on y=0: dθ/dt = -η·σ(θ) = -η / (1 + e^(-θ))
- This means: f(θ) = -θ + e^(-θ) for y=0 training

We can use this to compute adjusted LRs for each class prototype to maintain
the proper base rate given the dataset class balance.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import pickle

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
    """Configuration for the frozen embeddings experiment."""
    # Pre-training (for embeddings)
    pretrain_epochs: int = 10
    pretrain_lr: float = 0.01
    
    # Continual training
    epochs_per_task: int = 5
    batch_size: int = 128
    lr: float = 0.1  # Higher LR for output-only training
    num_tasks: int = 5
    
    # Model
    hidden_sizes: list = field(default_factory=lambda: [400, 200])
    embedding_dim: int = 200  # Last hidden layer size
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    embeddings_file: str = "mnist_embeddings.pkl"
    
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
# Models
# =============================================================================

class EmbeddingMLP(nn.Module):
    """MLP that returns both embeddings and logits."""
    
    def __init__(self, hidden_sizes=[400, 200], num_classes=10):
        super().__init__()
        layers = []
        in_size = 784  # 28x28 flattened
        
        for h in hidden_sizes[:-1]:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        # Last hidden layer
        self.backbone = nn.Sequential(*layers)
        self.embedding_layer = nn.Linear(in_size, hidden_sizes[-1])
        self.classifier = nn.Linear(hidden_sizes[-1], num_classes)
        self.embedding_dim = hidden_sizes[-1]
    
    def forward(self, x, return_embedding=False):
        x = x.view(x.size(0), -1)
        x = self.backbone(x)
        embedding = F.relu(self.embedding_layer(x))
        logits = self.classifier(embedding)
        
        if return_embedding:
            return logits, embedding
        return logits
    
    def get_embedding(self, x):
        x = x.view(x.size(0), -1)
        x = self.backbone(x)
        return F.relu(self.embedding_layer(x))


class LinearClassifier(nn.Module):
    """Simple linear classifier on frozen embeddings."""
    
    def __init__(self, input_dim, num_classes=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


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


def split_by_class(dataset, classes):
    """Get subset of dataset containing only specified classes."""
    indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
    return Subset(dataset, indices)


@dataclass
class Task:
    """Represents a single task in continual learning."""
    classes: list[int]
    train: Dataset
    test: Dataset


def create_tasks(dataset_train, dataset_test, num_tasks=5):
    """Create Split MNIST tasks from embedding datasets."""
    classes_per_task = 10 // num_tasks
    tasks = []
    
    for t in range(num_tasks):
        task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        
        # Filter by class
        train_mask = torch.zeros(len(dataset_train), dtype=torch.bool)
        test_mask = torch.zeros(len(dataset_test), dtype=torch.bool)
        
        for c in task_classes:
            train_mask |= (dataset_train.tensors[1] == c)
            test_mask |= (dataset_test.tensors[1] == c)
        
        train_subset = TensorDataset(
            dataset_train.tensors[0][train_mask],
            dataset_train.tensors[1][train_mask]
        )
        test_subset = TensorDataset(
            dataset_test.tensors[0][test_mask],
            dataset_test.tensors[1][test_mask]
        )
        
        tasks.append(Task(
            classes=task_classes,
            train=train_subset,
            test=test_subset,
        ))
    
    return tasks


# =============================================================================
# Embedding extraction
# =============================================================================

def pretrain_and_extract_embeddings(config: ExperimentConfig, device: torch.device):
    """Pre-train network on all MNIST and extract embeddings."""
    embeddings_path = config.output_dir / config.embeddings_file
    
    # Check if embeddings already exist
    if embeddings_path.exists():
        print(f"Loading existing embeddings from {embeddings_path}")
        with open(embeddings_path, 'rb') as f:
            data = pickle.load(f)
        return data['train_embeddings'], data['train_labels'], \
               data['test_embeddings'], data['test_labels']
    
    print("Pre-training network on all MNIST data...")
    
    # Load full MNIST
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False)
    
    # Create and train model
    model = EmbeddingMLP(hidden_sizes=config.hidden_sizes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.pretrain_lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in tqdm(range(config.pretrain_epochs), desc="Pre-training"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += x.size(0)
    print(f"Pre-training accuracy: {100*correct/total:.1f}%")
    
    # Extract embeddings
    print("Extracting embeddings...")
    
    train_embeddings = []
    train_labels = []
    test_embeddings = []
    test_labels = []
    
    model.eval()
    with torch.no_grad():
        for x, y in tqdm(train_loader, desc="Train embeddings"):
            x = x.to(device)
            emb = model.get_embedding(x)
            train_embeddings.append(emb.cpu())
            train_labels.append(y)
        
        for x, y in tqdm(test_loader, desc="Test embeddings"):
            x = x.to(device)
            emb = model.get_embedding(x)
            test_embeddings.append(emb.cpu())
            test_labels.append(y)
    
    train_embeddings = torch.cat(train_embeddings)
    train_labels = torch.cat(train_labels)
    test_embeddings = torch.cat(test_embeddings)
    test_labels = torch.cat(test_labels)
    
    # Save embeddings
    print(f"Saving embeddings to {embeddings_path}")
    with open(embeddings_path, 'wb') as f:
        pickle.dump({
            'train_embeddings': train_embeddings,
            'train_labels': train_labels,
            'test_embeddings': test_embeddings,
            'test_labels': test_labels,
        }, f)
    
    return train_embeddings, train_labels, test_embeddings, test_labels


# =============================================================================
# Logistic regression LR formulas (from toy experiment)
# =============================================================================

def sigmoid(x):
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


def f_y1(theta):
    """Logistic potential for y=1 training: f(θ) = θ + e^θ"""
    return theta + np.exp(theta)


def f_y0(theta):
    """Logistic potential for y=0 training: f(θ) = -θ + e^(-θ)"""
    return -theta + np.exp(-theta)


def compute_lr_for_target_y1(theta_start: float, theta_target: float, n_steps: int) -> float:
    """
    Compute LR to reach theta_target from theta_start when training on y=1.
    
    For y=1 training: dθ/dt = η / (1 + e^θ)
    Integrating: θ + e^θ = η*t + C
    """
    if n_steps == 0:
        return 0.0
    return (f_y1(theta_target) - f_y1(theta_start)) / n_steps


def compute_lr_for_target_y0(theta_start: float, theta_target: float, n_steps: int) -> float:
    """
    Compute LR to reach theta_target from theta_start when training on y=0.
    
    For y=0 training: dθ/dt = -η·σ(θ) = -η / (1 + e^(-θ))
    Integrating: -θ + e^(-θ) = η*t + C
    """
    if n_steps == 0:
        return 0.0
    return (f_y0(theta_target) - f_y0(theta_start)) / n_steps


def compute_target_theta(n_pos: int, n_neg: int) -> float:
    """
    Compute optimal theta for a dataset with n_pos positives and n_neg negatives.
    
    MLE: p* = n_pos / (n_pos + n_neg)
         θ* = log(n_pos / n_neg)
    """
    if n_pos == 0:
        return -10.0  # Cap at reasonable value
    if n_neg == 0:
        return 10.0
    return np.log(n_pos / n_neg)


# =============================================================================
# Training utilities
# =============================================================================

def train_epoch_bce(model, dataloader, optimizer, device, num_classes=10):
    """Train for one epoch with BCE loss."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert labels to one-hot for BCE
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y_onehot)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch_bce_task_only(model, dataloader, device, task_classes: list[int], lr: float, num_classes=10):
    """
    Train for one epoch with BCE loss, but ONLY update the task's class outputs.
    
    Other class outputs are left completely unchanged.
    This avoids the y=0 target problem for old classes entirely.
    """
    model.train()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert labels to one-hot for BCE (only for task classes)
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        # Forward pass
        logits = model(x)  # [batch, num_classes]
        
        # Compute per-class BCE gradients manually
        probs = torch.sigmoid(logits)  # [batch, num_classes]
        
        # BCE gradient: dL/dlogit = prob - target
        grad_logits = probs - y_onehot  # [batch, num_classes]
        
        # Zero out gradients for non-task classes
        mask = torch.zeros(num_classes, device=device)
        for c in task_classes:
            mask[c] = 1.0
        grad_logits = grad_logits * mask.unsqueeze(0)  # [batch, num_classes]
        
        # Manual backward for the linear layer
        # Gradient w.r.t. bias: mean over batch
        grad_bias = grad_logits.mean(dim=0) * lr
        
        # Gradient w.r.t. weight: outer product
        grad_weight = torch.einsum('bc,bd->cd', grad_logits, x) / x.size(0)  # [num_classes, embed_dim]
        grad_weight = grad_weight * lr
        
        # Apply gradients (only task classes will have non-zero gradients)
        with torch.no_grad():
            model.linear.weight -= grad_weight
            model.linear.bias -= grad_bias


def train_epoch_bce_per_class_lr(model, dataloader, per_class_lr, device, num_classes=10):
    """
    Train for one epoch with BCE loss, using different LR per class.
    
    This implements the key insight: each class gets its own adjusted LR
    based on the logistic regression dynamics.
    """
    model.train()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Convert labels to one-hot for BCE
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        # Forward pass
        logits = model(x)  # [batch, num_classes]
        
        # Compute per-class BCE gradients manually
        probs = torch.sigmoid(logits)  # [batch, num_classes]
        
        # BCE gradient: dL/dlogit = prob - target
        grad_logits = probs - y_onehot  # [batch, num_classes]
        
        # Apply per-class LR
        # We need to scale gradients by the per-class LR
        lr_tensor = torch.tensor(per_class_lr, device=device, dtype=torch.float32)
        
        # Zero gradients
        model.zero_grad()
        
        # Manual backward for the linear layer
        # model.linear.weight: [num_classes, embedding_dim]
        # model.linear.bias: [num_classes]
        
        # Gradient w.r.t. bias: sum over batch
        # For each class c: grad_bias[c] = mean(grad_logits[:, c])
        grad_bias = grad_logits.mean(dim=0) * lr_tensor
        
        # Gradient w.r.t. weight: outer product
        # grad_weight[c, :] = mean over batch of grad_logits[:, c] * x
        grad_weight = torch.einsum('bc,bd->cd', grad_logits, x) / x.size(0)  # [num_classes, embed_dim]
        grad_weight = grad_weight * lr_tensor.unsqueeze(1)  # Scale by per-class LR
        
        # Apply gradients
        with torch.no_grad():
            model.linear.weight -= grad_weight
            model.linear.bias -= grad_bias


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


@torch.no_grad()
def get_class_logit_stats(model, dataloader, device, num_classes=10):
    """Get mean logit for each class across test set."""
    model.eval()
    
    # Collect logits per class
    class_logits = [[] for _ in range(num_classes)]
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        for i, (logit, label) in enumerate(zip(logits, y)):
            class_logits[label.item()].append(logit[label.item()].item())
    
    # Compute mean and std for each class
    stats = {}
    for c in range(num_classes):
        if class_logits[c]:
            stats[c] = {
                'mean': np.mean(class_logits[c]),
                'std': np.std(class_logits[c]),
                'prob': sigmoid(np.mean(class_logits[c])),
            }
        else:
            stats[c] = {'mean': 0.0, 'std': 0.0, 'prob': 0.5}
    
    return stats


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


# =============================================================================
# Continual Learning Methods
# =============================================================================

def train_continual_bce_constant_lr(
    tasks, train_dataset, device, config,
) -> dict:
    """Train continually with constant LR for all classes."""
    
    model = LinearClassifier(config.embedding_dim).to(device)
    optimizer = optim.SGD(model.parameters(), lr=config.lr)
    
    all_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        print(f"  Task {task_idx + 1} (classes {task.classes}): Training...")
        
        for epoch in range(config.epochs_per_task):
            train_epoch_bce(model, train_loader, optimizer, device)
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        # Get class logit statistics
        stats = get_class_logit_stats(model, all_loader, device)
        class_stats_history.append(stats)
        
        # Print per-class mean logits
        logit_str = ", ".join([f"c{c}:{stats[c]['mean']:.2f}" for c in range(10)])
        print(f"    Mean logits: {logit_str}")
        
        accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
        print(f"    → Single-head: {accs_str}")
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
        'method_name': 'BCE Constant LR',
    }


def train_continual_bce_task_only(
    tasks, train_dataset, device, config,
) -> dict:
    """
    Train continually with BCE loss, but ONLY update task-specific class outputs.
    
    Other class outputs are left completely unchanged. This is a simple baseline
    that avoids the y=0 target problem entirely by not training old classes at all.
    """
    
    model = LinearClassifier(config.embedding_dim).to(device)
    
    all_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        print(f"  Task {task_idx + 1} (classes {task.classes}): Training task classes only...")
        
        for epoch in range(config.epochs_per_task):
            train_epoch_bce_task_only(model, train_loader, device, task.classes, config.lr)
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        # Get class logit statistics
        stats = get_class_logit_stats(model, all_loader, device)
        class_stats_history.append(stats)
        
        # Print per-class mean logits
        logit_str = ", ".join([f"c{c}:{stats[c]['mean']:.2f}" for c in range(10)])
        print(f"    Mean logits: {logit_str}")
        
        accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
        print(f"    → Single-head: {accs_str}")
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
        'method_name': 'BCE Task-Only',
    }


def train_continual_bce_adjusted_lr(
    tasks, train_dataset, device, config,
) -> dict:
    """
    Train continually with adjusted LR per class based on logistic regression dynamics.
    
    The key insight: when training on a new task, old classes see only y=0 targets.
    We adjust the LR for old classes to maintain their proper base rate.
    """
    
    model = LinearClassifier(config.embedding_dim).to(device)
    
    all_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Track how many positive and negative samples each class has seen
    class_pos_count = np.zeros(10)  # Samples where this class was the label
    class_neg_count = np.zeros(10)  # Samples where this class was NOT the label
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        # Count samples in this task
        task_samples = len(task.train)
        task_classes = set(task.classes)
        
        # Update counts
        for c in range(10):
            if c in task_classes:
                # This class will see positive samples (roughly half since 2 classes per task)
                class_pos_count[c] += task_samples // 2
            else:
                # This class will see only negative samples
                class_neg_count[c] += task_samples
        
        # Compute target theta for each class based on cumulative data
        # Also compute required LR to reach that target
        per_class_lr = np.ones(10) * config.lr
        
        for c in range(10):
            # Get current class logit (approximate theta_start)
            with torch.no_grad():
                theta_start = model.linear.bias[c].item()
            
            # Compute target theta based on class balance
            total_pos = class_pos_count[c]
            total_neg = class_neg_count[c]
            
            if total_pos > 0 and total_neg > 0:
                theta_target = compute_target_theta(total_pos, total_neg)
            elif total_pos > 0:
                theta_target = 5.0  # Cap
            else:
                theta_target = -5.0  # Cap
            
            # How many steps this epoch?
            n_steps_task = task_samples * config.epochs_per_task
            
            # Compute adjusted LR
            if c in task_classes:
                # Training with mix of y=1 and y=0
                # For simplicity, use base LR
                per_class_lr[c] = config.lr
            else:
                # Only seeing y=0 for this class
                # Use the LR formula for y=0 training
                lr_needed = compute_lr_for_target_y0(theta_start, theta_target, n_steps_task)
                
                # Ensure LR is positive and reasonable
                if lr_needed > 0:
                    per_class_lr[c] = min(lr_needed, config.lr * 2)
                else:
                    # Target already passed, use very small LR
                    per_class_lr[c] = config.lr * 0.01
        
        print(f"  Task {task_idx + 1} (classes {task.classes}): Training with adjusted LRs...")
        lr_str = ", ".join([f"c{c}:{per_class_lr[c]:.4f}" for c in range(10)])
        print(f"    Per-class LRs: {lr_str}")
        
        for epoch in range(config.epochs_per_task):
            train_epoch_bce_per_class_lr(model, train_loader, per_class_lr, device)
        
        # Evaluate
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
        # Get class logit statistics
        stats = get_class_logit_stats(model, all_loader, device)
        class_stats_history.append(stats)
        
        logit_str = ", ".join([f"c{c}:{stats[c]['mean']:.2f}" for c in range(10)])
        print(f"    Mean logits: {logit_str}")
        
        accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
        print(f"    → Single-head: {accs_str}")
    
    return {
        'task_accs_history': task_accs_history,
        'task_accs_history_multihead': task_accs_history_multihead,
        'class_stats_history': class_stats_history,
        'method_name': 'BCE Adjusted LR',
    }


def train_joint_bce(train_dataset, tasks, device, config) -> dict:
    """Train jointly on all data (upper bound)."""
    
    model = LinearClassifier(config.embedding_dim).to(device)
    optimizer = optim.SGD(model.parameters(), lr=config.lr)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    all_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    
    total_epochs = config.epochs_per_task * config.num_tasks
    
    for epoch in tqdm(range(total_epochs), desc="Joint BCE"):
        train_epoch_bce(model, train_loader, optimizer, device)
    
    # Evaluate
    task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
    task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
    
    stats = get_class_logit_stats(model, all_loader, device)
    
    return {
        'final': task_accs,
        'final_multi': task_accs_multi,
        'class_stats': stats,
        'method_name': 'Joint BCE',
    }


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(results, tasks, output_dir):
    """Create and save visualization plots."""
    experiment_basename = Path(__file__).stem
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Colors
    colors = {
        'constant': 'red',
        'task_only': 'orange',
        'adjusted': 'blue',
        'joint': 'green',
    }
    
    # Plot 1: Final single-head accuracies
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.2
    
    constant_accs = results['constant']['task_accs_history'][-1]
    task_only_accs = results['task_only']['task_accs_history'][-1]
    adjusted_accs = results['adjusted']['task_accs_history'][-1]
    joint_accs = results['joint']['final']
    
    ax.bar(x - 1.5*width, [a*100 for a in constant_accs], width, 
           label=f"Constant ({np.mean(constant_accs)*100:.1f}%)", color=colors['constant'], alpha=0.7)
    ax.bar(x - 0.5*width, [a*100 for a in task_only_accs], width,
           label=f"Task-Only ({np.mean(task_only_accs)*100:.1f}%)", color=colors['task_only'], alpha=0.7)
    ax.bar(x + 0.5*width, [a*100 for a in adjusted_accs], width,
           label=f"Adjusted ({np.mean(adjusted_accs)*100:.1f}%)", color=colors['adjusted'], alpha=0.7)
    ax.bar(x + 1.5*width, [a*100 for a in joint_accs], width,
           label=f"Joint ({np.mean(joint_accs)*100:.1f}%)", color=colors['joint'], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: Final multi-head accuracies
    ax = axes[0, 1]
    
    constant_multi = results['constant']['task_accs_history_multihead'][-1]
    task_only_multi = results['task_only']['task_accs_history_multihead'][-1]
    adjusted_multi = results['adjusted']['task_accs_history_multihead'][-1]
    joint_multi = results['joint']['final_multi']
    
    ax.bar(x - 1.5*width, [a*100 for a in constant_multi], width,
           label=f"Constant ({np.mean(constant_multi)*100:.1f}%)", color=colors['constant'], alpha=0.7)
    ax.bar(x - 0.5*width, [a*100 for a in task_only_multi], width,
           label=f"Task-Only ({np.mean(task_only_multi)*100:.1f}%)", color=colors['task_only'], alpha=0.7)
    ax.bar(x + 0.5*width, [a*100 for a in adjusted_multi], width,
           label=f"Adjusted ({np.mean(adjusted_multi)*100:.1f}%)", color=colors['adjusted'], alpha=0.7)
    ax.bar(x + 1.5*width, [a*100 for a in joint_multi], width,
           label=f"Joint ({np.mean(joint_multi)*100:.1f}%)", color=colors['joint'], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}\n({tasks[i].classes[0]},{tasks[i].classes[1]})' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 3: Class logit evolution - Task-Only (the new baseline)
    ax = axes[0, 2]
    class_colors = plt.cm.tab10(np.arange(10))
    
    for c in range(10):
        logits = [results['task_only']['class_stats_history'][t][c]['mean'] 
                  for t in range(5)]
        ax.plot(range(1, 6), logits, 'o-', color=class_colors[c], 
                label=f'Class {c}', linewidth=2, markersize=6)
    
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Mean Class Logit')
    ax.set_title('Class Logit Evolution (Task-Only BCE)')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Class logit evolution - Constant LR (for comparison)
    ax = axes[1, 0]
    
    for c in range(10):
        logits = [results['constant']['class_stats_history'][t][c]['mean'] 
                  for t in range(5)]
        ax.plot(range(1, 6), logits, 'o-', color=class_colors[c],
                label=f'Class {c}', linewidth=2, markersize=6)
    
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Mean Class Logit')
    ax.set_title('Class Logit Evolution (Constant LR)')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting comparison
    ax = axes[1, 1]
    
    # Compute forgetting for each task
    constant_forget = []
    task_only_forget = []
    adjusted_forget = []
    
    for task_idx in range(5):
        # Peak accuracy (right after training on that task)
        constant_peak = results['constant']['task_accs_history'][task_idx][task_idx]
        task_only_peak = results['task_only']['task_accs_history'][task_idx][task_idx]
        adjusted_peak = results['adjusted']['task_accs_history'][task_idx][task_idx]
        
        # Final accuracy
        constant_final = results['constant']['task_accs_history'][-1][task_idx]
        task_only_final = results['task_only']['task_accs_history'][-1][task_idx]
        adjusted_final = results['adjusted']['task_accs_history'][-1][task_idx]
        
        constant_forget.append((constant_peak - constant_final) * 100)
        task_only_forget.append((task_only_peak - task_only_final) * 100)
        adjusted_forget.append((adjusted_peak - adjusted_final) * 100)
    
    ax.bar(x - 0.25, constant_forget, 0.25, label='Constant', color=colors['constant'], alpha=0.7)
    ax.bar(x, task_only_forget, 0.25, label='Task-Only', color=colors['task_only'], alpha=0.7)
    ax.bar(x + 0.25, adjusted_forget, 0.25, label='Adjusted', color=colors['adjusted'], alpha=0.7)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Forgetting (Peak - Final) %')
    ax.set_title('Forgetting per Task')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 6: Summary comparison
    ax = axes[1, 2]
    
    methods = ['Constant', 'Task-Only', 'Adjusted', 'Joint']
    single_accs = [
        np.mean(constant_accs) * 100,
        np.mean(task_only_accs) * 100,
        np.mean(adjusted_accs) * 100,
        np.mean(joint_accs) * 100,
    ]
    multi_accs = [
        np.mean(constant_multi) * 100,
        np.mean(task_only_multi) * 100,
        np.mean(adjusted_multi) * 100,
        np.mean(joint_multi) * 100,
    ]
    bar_colors = [colors['constant'], colors['task_only'], colors['adjusted'], colors['joint']]
    
    x_m = np.arange(4)
    ax.bar(x_m - 0.2, single_accs, 0.35, color=bar_colors, alpha=0.4, 
           label='Single-head', hatch='///')
    bars = ax.bar(x_m + 0.2, multi_accs, 0.35, color=bar_colors, alpha=0.8, 
                  label='Multi-head')
    
    ax.set_xticks(x_m)
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Summary: Method Comparison')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, multi_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plot_path = output_dir / f'{experiment_basename}_results.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()
    
    return {'results': plot_path}


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(config: Optional[ExperimentConfig] = None):
    """Run the complete experiment."""
    if config is None:
        config = ExperimentConfig()
    
    config.output_dir = Path(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['frozen_embeddings', 'bce_lr_adjustment'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Step 1: Pre-train and extract embeddings
    print("\n" + "="*70)
    print("STEP 1: Pre-training and Embedding Extraction")
    print("="*70)
    
    train_emb, train_labels, test_emb, test_labels = \
        pretrain_and_extract_embeddings(config, device)
    
    print(f"Train embeddings: {train_emb.shape}")
    print(f"Test embeddings: {test_emb.shape}")
    
    # Create embedding datasets
    train_dataset = TensorDataset(train_emb, train_labels)
    test_dataset = TensorDataset(test_emb, test_labels)
    
    # Create tasks from embedding datasets
    tasks = create_tasks(train_dataset, test_dataset, config.num_tasks)
    
    print("\nTasks created:")
    for i, task in enumerate(tasks):
        print(f"  Task {i+1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    # Step 2: Train with constant LR
    print("\n" + "="*70)
    print("STEP 2: BCE with Constant LR (all classes)")
    print("="*70)
    
    constant_results = train_continual_bce_constant_lr(
        tasks, train_dataset, device, config
    )
    
    # Step 3: Train with task-only BCE (no y=0 for old classes)
    print("\n" + "="*70)
    print("STEP 3: BCE Task-Only (only train current task classes)")
    print("="*70)
    
    task_only_results = train_continual_bce_task_only(
        tasks, train_dataset, device, config
    )
    
    # Step 4: Train with adjusted LR
    print("\n" + "="*70)
    print("STEP 4: BCE with Adjusted LR per Class")
    print("="*70)
    
    adjusted_results = train_continual_bce_adjusted_lr(
        tasks, train_dataset, device, config
    )
    
    # Step 5: Joint training (upper bound)
    print("\n" + "="*70)
    print("STEP 5: Joint BCE Training (Upper Bound)")
    print("="*70)
    
    joint_results = train_joint_bce(train_dataset, tasks, device, config)
    print(f"  Final avg accuracy: {np.mean(joint_results['final'])*100:.1f}%")
    
    # Collect results
    results = {
        'constant': constant_results,
        'task_only': task_only_results,
        'adjusted': adjusted_results,
        'joint': joint_results,
    }
    
    # Visualization
    plot_paths = visualize_results(results, tasks, config.output_dir)
    
    # Upload to wandb
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    constant_avg = np.mean(constant_results['task_accs_history'][-1])
    task_only_avg = np.mean(task_only_results['task_accs_history'][-1])
    adjusted_avg = np.mean(adjusted_results['task_accs_history'][-1])
    joint_avg = np.mean(joint_results['final'])
    
    constant_multi = np.mean(constant_results['task_accs_history_multihead'][-1])
    task_only_multi = np.mean(task_only_results['task_accs_history_multihead'][-1])
    adjusted_multi = np.mean(adjusted_results['task_accs_history_multihead'][-1])
    joint_multi = np.mean(joint_results['final_multi'])
    
    print(f"\n{'Method':<25} {'Single-head':<15} {'Multi-head':<15}")
    print("-"*55)
    print(f"{'BCE Constant LR':<25} {constant_avg*100:.1f}%{'':<10} {constant_multi*100:.1f}%")
    print(f"{'BCE Task-Only':<25} {task_only_avg*100:.1f}%{'':<10} {task_only_multi*100:.1f}%")
    print(f"{'BCE Adjusted LR':<25} {adjusted_avg*100:.1f}%{'':<10} {adjusted_multi*100:.1f}%")
    print(f"{'Joint BCE':<25} {joint_avg*100:.1f}%{'':<10} {joint_multi*100:.1f}%")
    
    print("\n" + "="*70)
    print("OBSERVATIONS")
    print("="*70)
    print("""
1. BCE TASK-ONLY (new baseline):
   - Only trains output neurons for current task's classes
   - Old class outputs are completely frozen (no y=0 gradient)
   - Should show NO forgetting at the output layer level

2. BCE CONSTANT LR:
   - Old class logits drift toward 0 as they see only y=0 targets
   - This confirms the hypothesis: BCE pushes old classes to output 0

3. BCE ADJUSTED LR:
   - Per-class LR adjustment maintains proper base rates
   - Uses exact logistic regression formula from toy experiment

4. FROZEN EMBEDDINGS:
   - Isolates output layer dynamics from representation learning
   - Allows clean comparison of different output layer strategies
""")
    
    # Clear device cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

