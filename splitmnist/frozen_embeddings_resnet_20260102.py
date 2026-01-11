"""
Frozen Embeddings + BCE with LR Adjustment (ResNet Version)

Same as frozen_embeddings_bce_20260101.py but using ResNet for embedding extraction.

Experimental Design:
1. Train a ResNet network to high accuracy on all MNIST data (joint training)
2. Extract embeddings from the global average pooling layer → save as a fixed dataset
3. Train only the output layer (linear classifiers) with frozen embeddings
4. Apply insights from toy_1d_logistic_continued_training to adjust LR per class

ResNet architecture provides deeper residual features which may have different
embedding properties compared to MLP or LeNet features.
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
    from torch.utils.data import DataLoader, Dataset, TensorDataset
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
    embedding_dim: int = 64  # ResNet final feature dim before classifier
    
    # Output
    output_dir: Path = field(default_factory=lambda: Path(__file__).parent)
    embeddings_file: str = "mnist_embeddings_resnet.pkl"
    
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
# Models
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


class EmbeddingResNet(nn.Module):
    """
    Small ResNet adapted for MNIST (28x28 grayscale) with embedding extraction.
    
    Architecture:
    - Initial 3x3 conv (no striding, unlike ImageNet ResNet)
    - 3 residual stages with 2 blocks each
    - Global average pooling → 64-dim embedding
    - Linear classifier
    
    Embedding is extracted after global average pooling (64-dim).
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        
        # Initial conv (smaller than ImageNet version)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # Residual blocks
        self.layer1 = self._make_layer(16, 2, stride=1)
        self.layer2 = self._make_layer(32, 2, stride=2)
        self.layer3 = self._make_layer(64, 2, stride=2)
        
        # Classifier
        self.classifier = nn.Linear(64, num_classes)
        self.embedding_dim = 64
    
    def _make_layer(self, out_channels: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        # Ensure 4D input
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        embedding = out.view(out.size(0), -1)
        logits = self.classifier(embedding)
        
        if return_embedding:
            return logits, embedding
        return logits
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extract embedding (after global avg pool) without computing logits."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        return out.view(out.size(0), -1)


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
    """Pre-train ResNet on all MNIST and extract embeddings."""
    embeddings_path = config.output_dir / config.embeddings_file
    
    # Check if embeddings already exist
    if embeddings_path.exists():
        print(f"Loading existing embeddings from {embeddings_path}")
        with open(embeddings_path, 'rb') as f:
            data = pickle.load(f)
        return data['train_embeddings'], data['train_labels'], \
               data['test_embeddings'], data['test_labels']
    
    print("Pre-training ResNet on all MNIST data...")
    
    # Load full MNIST
    train_data = get_mnist(train=True)
    test_data = get_mnist(train=False)
    
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False)
    
    # Create and train model
    model = EmbeddingResNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.pretrain_lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in tqdm(range(config.pretrain_epochs), desc="Pre-training ResNet"):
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
    """
    if n_steps == 0:
        return 0.0
    return (f_y1(theta_target) - f_y1(theta_start)) / n_steps


def compute_lr_for_target_y0(theta_start: float, theta_target: float, n_steps: int) -> float:
    """
    Compute LR to reach theta_target from theta_start when training on y=0.
    """
    if n_steps == 0:
        return 0.0
    return (f_y0(theta_target) - f_y0(theta_start)) / n_steps


def compute_target_theta(n_pos: int, n_neg: int) -> float:
    """
    Compute optimal theta for a dataset with n_pos positives and n_neg negatives.
    """
    if n_pos == 0:
        return -10.0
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
    """
    model.train()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        logits = model(x)
        probs = torch.sigmoid(logits)
        grad_logits = probs - y_onehot
        
        mask = torch.zeros(num_classes, device=device)
        for c in task_classes:
            mask[c] = 1.0
        grad_logits = grad_logits * mask.unsqueeze(0)
        
        grad_bias = grad_logits.mean(dim=0) * lr
        grad_weight = torch.einsum('bc,bd->cd', grad_logits, x) / x.size(0)
        grad_weight = grad_weight * lr
        
        with torch.no_grad():
            model.linear.weight -= grad_weight
            model.linear.bias -= grad_bias


def train_epoch_bce_per_class_lr(model, dataloader, per_class_lr, device, num_classes=10):
    """
    Train for one epoch with BCE loss, using different LR per class.
    """
    model.train()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        y_onehot = F.one_hot(y, num_classes=num_classes).float()
        
        logits = model(x)
        probs = torch.sigmoid(logits)
        grad_logits = probs - y_onehot
        
        lr_tensor = torch.tensor(per_class_lr, device=device, dtype=torch.float32)
        
        model.zero_grad()
        
        grad_bias = grad_logits.mean(dim=0) * lr_tensor
        grad_weight = torch.einsum('bc,bd->cd', grad_logits, x) / x.size(0)
        grad_weight = grad_weight * lr_tensor.unsqueeze(1)
        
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
    
    class_logits = [[] for _ in range(num_classes)]
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        
        for i, (logit, label) in enumerate(zip(logits, y)):
            class_logits[label.item()].append(logit[label.item()].item())
    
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
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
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
        'method_name': 'BCE Constant LR',
    }


def train_continual_bce_task_only(
    tasks, train_dataset, device, config,
) -> dict:
    """
    Train continually with BCE loss, but ONLY update task-specific class outputs.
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
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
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
        'method_name': 'BCE Task-Only',
    }


def train_continual_bce_adjusted_lr(
    tasks, train_dataset, device, config,
) -> dict:
    """
    Train continually with adjusted LR per class based on logistic regression dynamics.
    """
    
    model = LinearClassifier(config.embedding_dim).to(device)
    
    all_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    
    class_pos_count = np.zeros(10)
    class_neg_count = np.zeros(10)
    
    task_accs_history = []
    task_accs_history_multihead = []
    class_stats_history = []
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=config.batch_size, shuffle=True)
        
        task_samples = len(task.train)
        task_classes = set(task.classes)
        
        for c in range(10):
            if c in task_classes:
                class_pos_count[c] += task_samples // 2
            else:
                class_neg_count[c] += task_samples
        
        per_class_lr = np.ones(10) * config.lr
        
        for c in range(10):
            with torch.no_grad():
                theta_start = model.linear.bias[c].item()
            
            total_pos = class_pos_count[c]
            total_neg = class_neg_count[c]
            
            if total_pos > 0 and total_neg > 0:
                theta_target = compute_target_theta(total_pos, total_neg)
            elif total_pos > 0:
                theta_target = 5.0
            else:
                theta_target = -5.0
            
            n_steps_task = task_samples * config.epochs_per_task
            
            if c in task_classes:
                per_class_lr[c] = config.lr
            else:
                lr_needed = compute_lr_for_target_y0(theta_start, theta_target, n_steps_task)
                
                if lr_needed > 0:
                    per_class_lr[c] = min(lr_needed, config.lr * 2)
                else:
                    per_class_lr[c] = config.lr * 0.01
        
        print(f"  Task {task_idx + 1} (classes {task.classes}): Training with adjusted LRs...")
        lr_str = ", ".join([f"c{c}:{per_class_lr[c]:.4f}" for c in range(10)])
        print(f"    Per-class LRs: {lr_str}")
        
        for epoch in range(config.epochs_per_task):
            train_epoch_bce_per_class_lr(model, train_loader, per_class_lr, device)
        
        task_accs = evaluate_all_tasks(model, tasks, device, config.batch_size)
        task_accs_multi = evaluate_all_tasks_multihead(model, tasks, device, config.batch_size)
        task_accs_history.append(task_accs)
        task_accs_history_multihead.append(task_accs_multi)
        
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
    fig.suptitle('Frozen Embeddings BCE Experiment (ResNet)', fontsize=14, fontweight='bold')
    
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
    
    # Plot 3: Class logit evolution - Task-Only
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
    
    # Plot 4: Class logit evolution - Constant LR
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
    
    constant_forget = []
    task_only_forget = []
    adjusted_forget = []
    
    for task_idx in range(5):
        constant_peak = results['constant']['task_accs_history'][task_idx][task_idx]
        task_only_peak = results['task_only']['task_accs_history'][task_idx][task_idx]
        adjusted_peak = results['adjusted']['task_accs_history'][task_idx][task_idx]
        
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
    
    device = get_device()
    print(f"Using device: {device}")
    
    wandb_run = None
    if config.use_wandb and WANDB_AVAILABLE:
        wandb_run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            tags=['frozen_embeddings', 'bce_lr_adjustment', 'resnet'],
            config={
                'epochs_per_task': config.epochs_per_task,
                'batch_size': config.batch_size,
                'lr': config.lr,
                'num_tasks': config.num_tasks,
                'model': 'ResNet',
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    print("\n" + "="*70)
    print("FROZEN EMBEDDINGS EXPERIMENT (ResNet)")
    print("="*70)
    
    print("\n" + "="*70)
    print("STEP 1: Pre-training ResNet and Embedding Extraction")
    print("="*70)
    
    train_emb, train_labels, test_emb, test_labels = \
        pretrain_and_extract_embeddings(config, device)
    
    print(f"Train embeddings: {train_emb.shape}")
    print(f"Test embeddings: {test_emb.shape}")
    
    train_dataset = TensorDataset(train_emb, train_labels)
    test_dataset = TensorDataset(test_emb, test_labels)
    
    tasks = create_tasks(train_dataset, test_dataset, config.num_tasks)
    
    print("\nTasks created:")
    for i, task in enumerate(tasks):
        print(f"  Task {i+1}: classes {task.classes}, {len(task.train)} train, {len(task.test)} test")
    
    print("\n" + "="*70)
    print("STEP 2: BCE with Constant LR (all classes)")
    print("="*70)
    
    constant_results = train_continual_bce_constant_lr(
        tasks, train_dataset, device, config
    )
    
    print("\n" + "="*70)
    print("STEP 3: BCE Task-Only (only train current task classes)")
    print("="*70)
    
    task_only_results = train_continual_bce_task_only(
        tasks, train_dataset, device, config
    )
    
    print("\n" + "="*70)
    print("STEP 4: BCE with Adjusted LR per Class")
    print("="*70)
    
    adjusted_results = train_continual_bce_adjusted_lr(
        tasks, train_dataset, device, config
    )
    
    print("\n" + "="*70)
    print("STEP 5: Joint BCE Training (Upper Bound)")
    print("="*70)
    
    joint_results = train_joint_bce(train_dataset, tasks, device, config)
    print(f"  Final avg accuracy: {np.mean(joint_results['final'])*100:.1f}%")
    
    results = {
        'constant': constant_results,
        'task_only': task_only_results,
        'adjusted': adjusted_results,
        'joint': joint_results,
    }
    
    plot_paths = visualize_results(results, tasks, config.output_dir)
    
    if wandb_run is not None:
        for name, path in plot_paths.items():
            wandb_run.log({name: wandb.Image(str(path))})
        wandb_run.finish()
    
    print("\n" + "="*70)
    print("SUMMARY (ResNet Embeddings)")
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
    
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    
    return results


if __name__ == "__main__":
    results = run_experiment()

