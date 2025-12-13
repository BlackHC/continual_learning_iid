"""
Continual Learning on Split MNIST: Online Curvature Estimation for LR Selection

This experiment uses online curvature estimation to automatically determine
the learning rate for continued training, based on the theory from 
lr_decay_multiple_datasets.md.

Key formula for continued training:
    η = (1 - w^(1/n)) / a

where:
- w = desired weight on old data (e.g., (k-1)/k for equal weighting of k tasks)
- n = number of training steps on new task  
- a = effective curvature (estimated online during training)

Approach:
1. Train task 1 with base LR, estimate curvature online
2. Use smoothed curvature estimate to compute LR for task 2
3. Continue for subsequent tasks, updating curvature estimate each task
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from tqdm import tqdm
from collections import deque
from torch.utils.data import Dataset

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset, ConcatDataset
    from torchvision import datasets, transforms
except ImportError:
    print("PyTorch and torchvision required. Install with:")
    print("  uv add torch torchvision")
    exit(1)


# ============================================================================
# Model
# ============================================================================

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


# ============================================================================
# Data utilities
# ============================================================================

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


# ============================================================================
# Online Curvature Estimation
# ============================================================================

class OnlineCurvatureEstimator:
    """
    Estimates effective curvature 'a' online during training.
    
    For each step, computes:
        a_eff = 2 * (expected_decrease - actual_decrease) / (lr^2 * ||∇L||^2)
    
    where expected_decrease = lr * ||∇L||^2 (first-order approximation)
    """
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.estimates = deque(maxlen=window_size)
        self.all_estimates = []  # Keep all for plotting
    
    def update(self, grad_norm_sq: float, loss_before: float, loss_after: float, lr: float):
        """Update curvature estimate from a training step."""
        if grad_norm_sq < 1e-10:
            return
        
        expected_decrease = lr * grad_norm_sq
        actual_decrease = loss_before - loss_after
        
        # a_eff = 2 * (expected - actual) / (lr^2 * ||∇L||^2)
        a_eff = 2 * (expected_decrease - actual_decrease) / (lr * lr * grad_norm_sq + 1e-10)
        a_eff = max(0, min(a_eff, 100))  # Clamp to reasonable range
        
        self.estimates.append(a_eff)
        self.all_estimates.append(a_eff)
    
    def get_estimate(self) -> float:
        """Get smoothed curvature estimate (median of recent values)."""
        if len(self.estimates) == 0:
            return 1.0  # Default fallback
        return float(np.median(list(self.estimates)))
    
    def get_mean(self) -> float:
        """Get mean of recent estimates."""
        if len(self.estimates) == 0:
            return 1.0
        return float(np.mean(list(self.estimates)))
    
    def reset_window(self):
        """Reset the sliding window (but keep all_estimates for plotting)."""
        self.estimates.clear()


def compute_balanced_lr(a: float, n_steps: int, num_old_tasks: int, num_total_tasks: int) -> float:
    """
    Compute LR for new task such that old tasks retain appropriate weight.
    
    For equal weighting of all tasks:
        w_old = (k-1)/k where k = num_total_tasks seen so far
        
    Formula: η = (1 - w_old^(1/n)) / a
    """
    if num_old_tasks == 0:
        # First task - no constraint, use a reasonable default
        return None  # Signal to use base_lr
    
    # Desired weight on old data for equal task weighting
    w_old = num_old_tasks / num_total_tasks
    
    # Compute decay factor needed
    gamma = w_old ** (1.0 / n_steps)
    
    # η = (1 - γ) / a
    lr = (1.0 - gamma) / a
    
    return lr


# ============================================================================
# Training utilities
# ============================================================================

def train_epoch_with_curvature(
    model, dataloader, optimizer, criterion, device, 
    curvature_estimator: OnlineCurvatureEstimator,
    lr: float
):
    """Train for one epoch while estimating curvature online."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Forward pass and compute gradients
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss_before = loss.item()
        loss.backward()
        
        # Compute gradient norm squared
        grad_norm_sq = sum(
            (p.grad ** 2).sum().item() 
            for p in model.parameters() if p.grad is not None
        )
        
        # Take optimizer step
        optimizer.step()
        
        # Compute loss after step (on same batch)
        with torch.no_grad():
            logits_after = model(x)
            loss_after = criterion(logits_after, y).item()
        
        # Update curvature estimate
        curvature_estimator.update(grad_norm_sq, loss_before, loss_after, lr)
        
        total_loss += loss_before * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch (without curvature estimation)."""
    model.train()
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


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return correct / total if total > 0 else 0


def evaluate_all_tasks(model, tasks, device, batch_size=256) -> list[float]:
    """Evaluate on all tasks."""
    accs = []
    for task in tasks:
        loader = DataLoader(task.test, batch_size=batch_size, shuffle=False)
        acc = evaluate(model, loader, device)
        accs.append(acc)
    return accs


@torch.no_grad()
def debug_predictions(model, tasks, device, batch_size=256):
    """Debug: show what the model is predicting for each task."""
    model.eval()
    print("\n  [DEBUG] Prediction distribution per task:")
    for task_idx, task in enumerate(tasks):
        loader = DataLoader(task.test, batch_size=batch_size, shuffle=False)
        all_preds = []
        all_labels = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Count predictions per class
        pred_counts = np.bincount(all_preds, minlength=10)
        label_counts = np.bincount(all_labels, minlength=10)
        
        # Show which classes are being predicted
        top_preds = np.argsort(pred_counts)[::-1][:3]
        print(f"    Task {task_idx+1} (classes {task.classes}): "
              f"preds → {dict(zip(top_preds, pred_counts[top_preds]))}, "
              f"correct={np.mean(all_preds == all_labels)*100:.1f}%")


# ============================================================================
# Continual learning experiments
# ============================================================================

@dataclass
class ContinualResult:
    """Results from a continual learning run."""
    task_accs_history: list  # [after_task_idx][task_idx] = accuracy
    lrs: list
    final_task_accs: list
    final_avg_acc: float
    forgetting: dict  # task_idx -> (initial_acc, final_acc)
    curvature_estimates: list = None  # Per-task curvature estimates
    all_curvatures: list = None  # All curvature values for plotting


def train_continual_with_curvature(
    tasks,
    device,
    base_lr: float,
    epochs_per_task: int,
    batch_size: int,
    verbose: bool = True,
    lr_mode: str = "formula",  # "formula", "constant", or "heuristic"
) -> ContinualResult:
    """
    Train model continually using online curvature estimation.
    
    lr_mode:
        - "formula": Use η = (1 - w^(1/n)) / a from the theory
        - "constant": Use constant LR (baseline for comparison)
        - "heuristic": Use factor-based decay (for comparison)
    """
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    curvature_estimator = OnlineCurvatureEstimator(window_size=50)
    
    task_accs_history = []
    forgetting = {}
    lrs_used = []
    curvature_estimates = []
    
    # Track curvature across all training
    current_curvature = None
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        n_steps = len(train_loader) * epochs_per_task
        
        # Determine LR for this task
        if lr_mode == "constant":
            lr = base_lr
        elif lr_mode == "formula" and current_curvature is not None:
            # Use formula: η = (1 - w^(1/n)) / a
            # For task k, we want old data to have weight (k-1)/k
            lr = compute_balanced_lr(
                a=current_curvature,
                n_steps=n_steps,
                num_old_tasks=task_idx,
                num_total_tasks=task_idx + 1,
            )
            if lr is None:
                lr = base_lr
            # Clamp LR to reasonable range
            # lr = max(lr, base_lr * 0.01)  # Don't go below 1% of base
            lr = min(lr, base_lr)  # Don't exceed base
        else:
            lr = base_lr
        
        lrs_used.append(lr)
        
        if verbose:
            curv_str = f", a_est={current_curvature:.2f}" if current_curvature else ""
            print(f"  Task {task_idx + 1}/5: LR = {lr:.6f}, n_steps = {n_steps}{curv_str}")
        
        optimizer = optim.SGD(model.parameters(), lr=lr)
        
        # Reset curvature window for new task (but keep history)
        curvature_estimator.reset_window()
        
        # Train on current task with curvature estimation
        for epoch in range(epochs_per_task):
            train_epoch_with_curvature(
                model, train_loader, optimizer, criterion, device,
                curvature_estimator, lr
            )
        
        # Update curvature estimate for next task
        current_curvature = curvature_estimator.get_estimate()
        curvature_estimates.append(current_curvature)
        
        if verbose:
            print(f"    → Curvature estimate after task {task_idx + 1}: {current_curvature:.2f}")
        
        # Evaluate on all tasks
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        
        if verbose:
            accs_str = ", ".join([f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(task_accs)])
            print(f"    → Accuracies: {accs_str}")
            # Debug: show what model is predicting
            debug_predictions(model, tasks, device, batch_size)
        
        # Track forgetting for tasks we've seen
        for prev_task in range(task_idx + 1):
            if prev_task == task_idx:
                forgetting[prev_task] = (task_accs[prev_task], None)
            else:
                initial = forgetting[prev_task][0]
                forgetting[prev_task] = (initial, task_accs[prev_task])
    
    # Final stats
    final_task_accs = task_accs_history[-1]
    final_avg_acc = np.mean(final_task_accs)
    
    # Finalize forgetting dict
    for task_idx in forgetting:
        initial, final = forgetting[task_idx]
        if final is None:
            final = initial
        forgetting[task_idx] = (initial, final)
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        lrs=lrs_used,
        final_task_accs=final_task_accs,
        final_avg_acc=final_avg_acc,
        forgetting=forgetting,
        curvature_estimates=curvature_estimates,
        all_curvatures=curvature_estimator.all_estimates,
    )


def train_epoch_with_lr_decay(model, dataloader, optimizer, criterion, device, base_lr, decay_factor, global_step):
    """Train for one epoch with per-step exponential LR decay."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        # Update LR for this step: lr = base_lr * (decay_factor ** step)
        current_lr = base_lr * (decay_factor ** global_step[0])
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        global_step[0] += 1  # Increment step counter
        
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    
    return total_loss / total, correct / total


def train_continual_simple(
    tasks,
    device,
    base_lr: float,
    decay_factor: float,  # Exponential decay factor per step
    epochs_per_task: int,
    batch_size: int,
    verbose: bool = False,
) -> ContinualResult:
    """
    Train model continually with per-step exponential LR decay.
    
    LR decays as: lr = base_lr * (decay_factor ** step)
    where step is the global training step number.
    """
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=base_lr)
    
    task_accs_history = []
    forgetting = {}
    global_step = [0]  # Use list to allow modification in nested function
    lrs_used = []  # Track LR at start of each task
    
    for task_idx, task in enumerate(tasks):
        train_loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
        
        # Get current LR at start of task
        current_lr = base_lr * (decay_factor ** global_step[0])
        lrs_used.append(current_lr)
        
        if verbose:
            print(f"  Task {task_idx + 1}: starting LR = {current_lr:.6f} (step {global_step[0]})")
        
        # Train on current task with per-step decay
        for epoch in range(epochs_per_task):
            train_epoch_with_lr_decay(model, train_loader, optimizer, criterion, device, 
                                      base_lr, decay_factor, global_step)
        
        # Evaluate on all tasks
        task_accs = evaluate_all_tasks(model, tasks, device, batch_size)
        task_accs_history.append(task_accs)
        
        # Track forgetting for tasks we've seen
        for prev_task in range(task_idx + 1):
            if prev_task == task_idx:
                # Just learned this task
                forgetting[prev_task] = (task_accs[prev_task], None)
            else:
                # Update final accuracy
                initial = forgetting[prev_task][0]
                forgetting[prev_task] = (initial, task_accs[prev_task])
    
    # Final stats
    final_task_accs = task_accs_history[-1]
    final_avg_acc = np.mean(final_task_accs)
    
    # Finalize forgetting dict
    for task_idx in forgetting:
        initial, final = forgetting[task_idx]
        if final is None:
            final = initial
        forgetting[task_idx] = (initial, final)
    
    return ContinualResult(
        task_accs_history=task_accs_history,
        lrs=lrs_used,
        final_task_accs=final_task_accs,
        final_avg_acc=final_avg_acc,
        forgetting=forgetting,
    )


def train_joint(tasks, device, lr, epochs, batch_size):
    """Train jointly on all tasks (upper bound)."""
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    all_train = ConcatDataset([task.train for task in tasks])
    train_loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
    
    for epoch in tqdm(range(epochs), desc="Joint training"):
        train_epoch(model, train_loader, optimizer, criterion, device)
    
    return evaluate_all_tasks(model, tasks, device)


# ============================================================================
# Main experiment: Sweep over LR reduction factors (commented out)
# ============================================================================

# def run_lr_sweep(
#     tasks,
#     device,
#     base_lr: float,
#     epochs_per_task: int,
#     batch_size: int,
#     reduction_factors: list,
# ):
#     """
#     Sweep over different LR reduction factors to find the Pareto frontier.
#     
#     For task k (k > 0), we use LR = base_lr * factor^k
#     """
#     results = {}
# 
#     for factor in tqdm(reduction_factors, desc="LR reduction factors"):
#         # Create LR schedule: base_lr * factor^task_idx
#         lr_schedule = [base_lr * (factor ** task_idx) for task_idx in range(len(tasks))]
#         
#         result = train_continual_simple(
#             tasks, device, 
#             lr_schedule=lr_schedule,
#             epochs_per_task=epochs_per_task,
#             batch_size=batch_size,
#         )
#         results[factor] = result
# 
#     return results


def run_experiment():
    """Run the full continual learning experiment with online curvature estimation."""
    # Add support for macOS MPS (Apple Silicon)
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create tasks
    print("\nCreating Split MNIST tasks...")
    tasks = create_tasks(num_tasks=5)
    for i, task in enumerate(tasks):
        print(f"  Task {i + 1}: classes {task.classes}, "
              f"{len(task.train)} train, {len(task.test)} test")
    
    # Settings
    base_lr = 0.01
    epochs_per_task = 2
    batch_size = 128
    
    # Joint training (upper bound)
    print("\nJoint training (upper bound)...")
    joint_accs = train_joint(tasks, device, lr=base_lr, epochs=epochs_per_task*len(tasks), batch_size=batch_size)
    joint_avg = np.mean(joint_accs)
    print(f"  Joint average: {joint_avg*100:.1f}%")
    
    # ========================================================================
    # Run three methods: constant LR, formula-based, and heuristic
    # ========================================================================
    
    print("\n" + "="*70)
    print("METHOD 1: Constant LR (baseline - catastrophic forgetting)")
    print("="*70)
    const_result = train_continual_with_curvature(
        tasks, device, 
        base_lr=base_lr,
        epochs_per_task=epochs_per_task,
        batch_size=batch_size,
        lr_mode="constant",
        verbose=True,
    )
    
    print("\n" + "="*70)
    print("METHOD 2: Formula-based LR using online curvature estimation")
    print("="*70)
    print("Using: η = (1 - w^(1/n)) / a")
    print("where w = (k-1)/k for equal task weighting, a = online curvature estimate")
    formula_result = train_continual_with_curvature(
        tasks, device, 
        base_lr=base_lr,
        epochs_per_task=epochs_per_task,
        batch_size=batch_size,
        lr_mode="formula",
        verbose=True,
    )
    
    # Also run a heuristic factor-based decay for comparison
    print("\n" + "="*70)
    print("METHOD 3: Heuristic (global exponential decay, factor=0.99 per step)")
    print("="*70)
    heuristic_result = train_continual_simple(
        tasks, device,
        base_lr=base_lr,
        decay_factor=0.99,
        epochs_per_task=epochs_per_task,
        batch_size=batch_size,
        verbose=True,
    )
    
    # ========================================================================
    # Visualization
    # ========================================================================
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Final task accuracies comparison
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.2
    ax.bar(x - 1.5*width, [a*100 for a in const_result.final_task_accs], width, 
           label=f'Constant LR (avg={const_result.final_avg_acc*100:.1f}%)', color='red', alpha=0.7)
    ax.bar(x - 0.5*width, [a*100 for a in formula_result.final_task_accs], width,
           label=f'Formula-based (avg={formula_result.final_avg_acc*100:.1f}%)', color='blue', alpha=0.7)
    ax.bar(x + 0.5*width, [a*100 for a in heuristic_result.final_task_accs], width,
           label=f'Heuristic 0.7x (avg={heuristic_result.final_avg_acc*100:.1f}%)', color='orange', alpha=0.7)
    ax.bar(x + 1.5*width, [a*100 for a in joint_accs], width,
           label=f'Joint (avg={joint_avg*100:.1f}%)', color='green', alpha=0.7)
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    # Plot 2: LR schedules used
    ax = axes[0, 1]
    ax.plot(range(1, 6), const_result.lrs, 'ro-', label='Constant', linewidth=2, markersize=8)
    ax.plot(range(1, 6), formula_result.lrs, 'bs-', label='Formula-based', linewidth=2, markersize=8)
    ax.plot(range(1, 6), heuristic_result.lrs, 'g^-', label='Heuristic 0.7x', linewidth=2, markersize=8)
    ax.set_xlabel('Task #')
    ax.set_ylabel('Learning Rate')
    ax.set_title('LR Schedules Used')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Curvature estimates over training
    ax = axes[0, 2]
    if formula_result.all_curvatures:
        # Smooth the curvature trace
        curv = formula_result.all_curvatures
        window = 20
        if len(curv) > window:
            curv_smooth = np.convolve(curv, np.ones(window)/window, mode='valid')
            ax.plot(range(len(curv_smooth)), curv_smooth, 'b-', linewidth=1.5, alpha=0.8)
        ax.plot(range(len(curv)), curv, 'b-', alpha=0.2, linewidth=0.5)
        
        # Mark task boundaries
        steps_per_task = len(curv) // 5
        for i in range(1, 5):
            ax.axvline(x=i*steps_per_task, color='red', linestyle='--', alpha=0.5)
        
        # Add curvature estimates
        for i, c in enumerate(formula_result.curvature_estimates):
            task_end = (i + 1) * steps_per_task
            ax.annotate(f'a={c:.1f}', (task_end, c), fontsize=8, color='red')
    
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective Curvature (a)')
    ax.set_title('Online Curvature Estimation')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Forgetting over time (constant LR)
    ax = axes[1, 0]
    task_accs = const_result.task_accs_history
    for task_idx in range(5):
        accs = []
        for after_task, all_accs in enumerate(task_accs):
            if task_idx <= after_task:
                accs.append(all_accs[task_idx])
        if accs:
            x_vals = list(range(task_idx + 1, task_idx + 1 + len(accs)))
            ax.plot(x_vals, [a*100 for a in accs], 'o-', 
                   label=f'Task {task_idx + 1}', linewidth=2)
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Over Time (Constant LR)')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Forgetting over time (formula-based)
    ax = axes[1, 1]
    task_accs = formula_result.task_accs_history
    for task_idx in range(5):
        accs = []
        for after_task, all_accs in enumerate(task_accs):
            if task_idx <= after_task:
                accs.append(all_accs[task_idx])
        if accs:
            x_vals = list(range(task_idx + 1, task_idx + 1 + len(accs)))
            ax.plot(x_vals, [a*100 for a in accs], 'o-', 
                   label=f'Task {task_idx + 1}', linewidth=2)
    ax.set_xlabel('After Training on Task #')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Forgetting Over Time (Formula-based LR)')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary comparison
    ax = axes[1, 2]
    methods = ['Constant\nLR', 'Formula\n(online a)', 'Heuristic\n(0.7x)', 'Joint\n(upper bound)']
    avg_accs = [
        const_result.final_avg_acc * 100,
        formula_result.final_avg_acc * 100,
        heuristic_result.final_avg_acc * 100,
        joint_avg * 100,
    ]
    colors = ['red', 'blue', 'orange', 'green']
    bars = ax.bar(methods, avg_accs, color=colors, alpha=0.7)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Method Comparison')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, avg_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('mnist_continual.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nVisualization saved to mnist_continual.png")
    
    # ========================================================================
    # Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("SUMMARY: Online Curvature-Based LR Selection")
    print("="*70)
    
    print("\nMethod comparison:")
    print(f"{'Method':<25} {'Avg Acc':<10} {'T1 Acc':<10} {'T5 Acc':<10}")
    print("-"*55)
    print(f"{'Constant LR':<25} {const_result.final_avg_acc*100:<10.1f} "
          f"{const_result.final_task_accs[0]*100:<10.1f} "
          f"{const_result.final_task_accs[4]*100:<10.1f}")
    print(f"{'Formula (online a)':<25} {formula_result.final_avg_acc*100:<10.1f} "
          f"{formula_result.final_task_accs[0]*100:<10.1f} "
          f"{formula_result.final_task_accs[4]*100:<10.1f}")
    print(f"{'Heuristic (0.7x)':<25} {heuristic_result.final_avg_acc*100:<10.1f} "
          f"{heuristic_result.final_task_accs[0]*100:<10.1f} "
          f"{heuristic_result.final_task_accs[4]*100:<10.1f}")
    print(f"{'Joint (upper bound)':<25} {joint_avg*100:<10.1f} "
          f"{joint_accs[0]*100:<10.1f} "
          f"{joint_accs[4]*100:<10.1f}")
    
    print("\nCurvature estimates per task:")
    if formula_result.curvature_estimates:
        for i, c in enumerate(formula_result.curvature_estimates):
            print(f"  After task {i+1}: a = {c:.2f}")
    
    print("\nLR schedule (formula-based):")
    for i, lr in enumerate(formula_result.lrs):
        print(f"  Task {i+1}: η = {lr:.6f}")
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("""
1. ONLINE CURVATURE ESTIMATION:
   - We estimate 'a' during training by measuring loss decrease per step
   - Formula: a = 2*(expected - actual) / (η² ||∇L||²)
   - Curvature stabilizes within each task

2. FORMULA-BASED LR SELECTION:
   - Uses η = (1 - w^(1/n)) / a
   - w = (k-1)/k for equal weighting of k tasks
   - Automatically reduces LR based on estimated curvature

3. COMPARISON:
   - Formula-based approach uses curvature estimates to determine LR
   - Results depend heavily on curvature accuracy
   - The formula tends to be conservative (small LRs) when curvature is high

4. CHALLENGES:
   - Curvature changes at task boundaries
   - Using end-of-task curvature as estimate for next task may not be ideal
   - The 1D theory assumes stable curvature which doesn't fully hold
""")


if __name__ == "__main__":
    run_experiment()
