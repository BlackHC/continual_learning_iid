"""
Continual Adam: Adam with persistent curvature memory across tasks.

Key insight: Standard Adam's second moment v decays, forgetting old task curvature.
Continual Adam accumulates v across tasks, approximating (H_old + H_current)^(-1).

Update rule:
    m = β₁ m + (1 - β₁) g           # Standard momentum
    v = β₂ v + (1 - β₂) g²          # Current task second moment
    Δθ = -η m / √(v_old + v + ε)    # Use accumulated curvature

At task boundaries: v_old += v (or v_old = v_old + snapshot)
"""

import torch
from torch.optim import Optimizer
from typing import Optional


class ContinualAdam(Optimizer):
    """
    Adam optimizer that accumulates second moment across tasks.
    
    At task boundaries, call `accumulate_task()` to add current v to v_old.
    This prevents forgetting of old task's curvature information.
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
        accumulation_mode: str = "add",  # "add", "max", "ema", or "weighted"
        ema_decay: float = 0.9,  # Only used if accumulation_mode="ema"
    ):
        """
        Args:
            params: Model parameters
            lr: Learning rate
            betas: Coefficients for computing running averages (β₁, β₂)
            eps: Term added for numerical stability
            weight_decay: L2 regularization
            accumulation_mode: How to combine old and new curvature:
                - "add": v_old += v (sum of all task curvatures)
                - "max": v_old = max(v_old, v) (peak curvature)
                - "ema": v_old = decay * v_old + (1-decay) * v
                - "weighted": step-weighted average across tasks
            ema_decay: Decay rate for EMA accumulation
        """
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            accumulation_mode=accumulation_mode, ema_decay=ema_decay
        )
        super().__init__(params, defaults)
        # Track total steps for weighted mode
        self.total_old_steps = 0
    
    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('ContinualAdam does not support sparse gradients')
                
                state = self.state[p]
                
                # Initialize state
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p)  # First moment
                    state['v'] = torch.zeros_like(p)  # Second moment (current task)
                    state['v_old'] = torch.zeros_like(p)  # Accumulated second moment
                
                m, v, v_old = state['m'], state['v'], state['v_old']
                state['step'] += 1
                
                # Weight decay
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])
                
                # Update biased first moment estimate
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Update biased second moment estimate
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                m_hat = m / bias_correction1
                v_hat = v / bias_correction2
                
                # Key difference: use v_old + v_hat instead of just v_hat
                # For weighted mode, normalize by total steps
                if group['accumulation_mode'] == 'weighted' and self.total_old_steps > 0:
                    # Weighted combination: treats each step equally across all tasks
                    total_steps = self.total_old_steps + state['step']
                    w_old = self.total_old_steps / total_steps
                    w_current = state['step'] / total_steps
                    v_combined = w_old * v_old + w_current * v_hat
                else:
                    v_combined = v_old + v_hat
                
                # Update parameters
                p.addcdiv_(m_hat, v_combined.sqrt().add_(group['eps']), value=-group['lr'])
        
        return loss
    
    @torch.no_grad()
    def accumulate_task(self, reset_current: bool = True):
        """
        Called at task boundary to accumulate curvature information.
        
        Args:
            reset_current: If True, reset v and m for the new task.
                          If False, keep the momentum going.
        """
        # Get current task steps (from first param with state)
        current_steps = 0
        for group in self.param_groups:
            for p in group['params']:
                if p in self.state and 'step' in self.state[p]:
                    current_steps = self.state[p]['step']
                    break
            if current_steps > 0:
                break
        
        for group in self.param_groups:
            mode = group['accumulation_mode']
            ema_decay = group['ema_decay']
            beta2 = group['betas'][1]
            
            for p in group['params']:
                if p not in self.state:
                    continue
                
                state = self.state[p]
                if 'v' not in state:
                    continue
                
                v = state['v']
                v_old = state['v_old']
                
                # Bias-correct v before accumulating
                if state['step'] > 0:
                    bias_correction2 = 1 - beta2 ** state['step']
                    v_corrected = v / bias_correction2
                else:
                    v_corrected = v
                
                # Accumulate based on mode
                if mode == "add":
                    v_old.add_(v_corrected)
                elif mode == "max":
                    torch.maximum(v_old, v_corrected, out=v_old)
                elif mode == "ema":
                    v_old.mul_(ema_decay).add_(v_corrected, alpha=1 - ema_decay)
                elif mode == "weighted":
                    # Step-weighted running average
                    if self.total_old_steps == 0:
                        # First task: just copy
                        v_old.copy_(v_corrected)
                    else:
                        # Weighted merge: v_old = (n_old * v_old + n_new * v_new) / (n_old + n_new)
                        total = self.total_old_steps + current_steps
                        v_old.mul_(self.total_old_steps / total)
                        v_old.add_(v_corrected, alpha=current_steps / total)
                
                # Optionally reset for new task
                if reset_current:
                    state['v'].zero_()
                    state['m'].zero_()
                    state['step'] = 0
        
        # Update total old steps for weighted mode
        self.total_old_steps += current_steps
    
    @torch.no_grad()
    def get_curvature_stats(self):
        """Return statistics about accumulated curvature."""
        v_old_norms = []
        v_current_norms = []
        
        for group in self.param_groups:
            for p in group['params']:
                if p in self.state and 'v_old' in self.state[p]:
                    v_old_norms.append(self.state[p]['v_old'].norm().item())
                    v_current_norms.append(self.state[p]['v'].norm().item())
        
        return {
            'v_old_total': sum(v_old_norms),
            'v_current_total': sum(v_current_norms),
            'ratio': sum(v_old_norms) / (sum(v_current_norms) + 1e-10),
        }


# =============================================================================
# Test on Split MNIST
# =============================================================================

if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    from dataclasses import dataclass
    from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import datasets, transforms
    from tqdm import tqdm
    
    # Model
    class SimpleMLP(nn.Module):
        def __init__(self, hidden_sizes=[400, 200], num_classes=10):
            super().__init__()
            layers = []
            in_size = 784
            for h in hidden_sizes:
                layers.append(nn.Linear(in_size, h))
                layers.append(nn.ReLU())
                in_size = h
            layers.append(nn.Linear(in_size, num_classes))
            self.net = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.net(x.view(x.size(0), -1))
    
    # Data
    @dataclass
    class Task:
        classes: list[int]
        train: Dataset
        test: Dataset
    
    def get_mnist(train=True):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return datasets.MNIST('./data', train=train, download=True, transform=transform)
    
    def split_by_class(dataset, classes):
        indices = [i for i, (_, label) in enumerate(dataset) if label in classes]
        return Subset(dataset, indices)
    
    def create_tasks(num_tasks=5):
        train_data = get_mnist(train=True)
        test_data = get_mnist(train=False)
        classes_per_task = 10 // num_tasks
        tasks = []
        for t in range(num_tasks):
            task_classes = list(range(t * classes_per_task, (t + 1) * classes_per_task))
            tasks.append(Task(
                classes=task_classes,
                train=split_by_class(train_data, task_classes),
                test=split_by_class(test_data, task_classes),
            ))
        return tasks
    
    # Training
    def train_epoch(model, dataloader, optimizer, criterion, device):
        model.train()
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    
    @torch.no_grad()
    def evaluate(model, dataloader, device):
        model.eval()
        correct = total = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += x.size(0)
        return correct / total
    
    @torch.no_grad()
    def evaluate_multihead(model, dataloader, device, classes):
        model.eval()
        correct = total = 0
        classes_t = torch.tensor(classes, device=device)
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x).index_select(1, classes_t)
            pred = classes_t[logits.argmax(1)]
            correct += (pred == y).sum().item()
            total += x.size(0)
        return correct / total
    
    def evaluate_all(model, tasks, device, multihead=False):
        accs = []
        for task in tasks:
            loader = DataLoader(task.test, batch_size=256, shuffle=False)
            if multihead:
                accs.append(evaluate_multihead(model, loader, device, task.classes))
            else:
                accs.append(evaluate(model, loader, device))
        return accs
    
    # Run experiment
    def run_continual(tasks, device, optimizer_class, optimizer_kwargs, 
                      epochs_per_task=2, batch_size=128, name="", accumulate=False,
                      verbose=True):
        model = SimpleMLP().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
        
        history = []
        history_multi = []
        
        for task_idx, task in enumerate(tasks):
            loader = DataLoader(task.train, batch_size=batch_size, shuffle=True)
            
            for epoch in range(epochs_per_task):
                train_epoch(model, loader, optimizer, criterion, device)
            
            # Accumulate curvature at task boundary
            if accumulate and hasattr(optimizer, 'accumulate_task'):
                optimizer.accumulate_task(reset_current=True)
            
            accs = evaluate_all(model, tasks, device, multihead=False)
            accs_multi = evaluate_all(model, tasks, device, multihead=True)
            history.append(accs)
            history_multi.append(accs_multi)
            
            if verbose:
                print(f"  {name} Task {task_idx+1}: " + 
                      ", ".join(f"T{i+1}:{a*100:.1f}%" for i, a in enumerate(accs)))
        
        return {
            'history': history,
            'history_multi': history_multi,
            'final': history[-1],
            'final_multi': history_multi[-1],
            'avg': np.mean(history[-1]),
            'avg_multi': np.mean(history_multi[-1]),
        }
    
    def train_joint(tasks, device, optimizer_class, optimizer_kwargs, 
                    epochs=10, batch_size=128, name="", verbose=True):
        model = SimpleMLP().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
        
        all_train = ConcatDataset([t.train for t in tasks])
        loader = DataLoader(all_train, batch_size=batch_size, shuffle=True)
        
        iterator = tqdm(range(epochs), desc=name) if verbose else range(epochs)
        for epoch in iterator:
            train_epoch(model, loader, optimizer, criterion, device)
        
        return {
            'final': evaluate_all(model, tasks, device, multihead=False),
            'final_multi': evaluate_all(model, tasks, device, multihead=True),
            'avg': np.mean(evaluate_all(model, tasks, device, multihead=False)),
            'avg_multi': np.mean(evaluate_all(model, tasks, device, multihead=True)),
        }
    
    # Main
    device = torch.device('cuda' if torch.cuda.is_available() else 
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Run multiple seeds for statistical significance
    num_seeds = 5
    all_results = {
        'sgd': [],
        'adam': [],
        'continual_adam': [],
        'continual_adam_max': [],
        'continual_adam_weighted': [],
        'joint_adam': [],
    }
    
    for seed in range(num_seeds):
        print(f"\n{'#'*60}")
        print(f"# SEED {seed + 1}/{num_seeds}")
        print(f"{'#'*60}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        tasks = create_tasks(5)
        
        # Standard Adam (baseline)
        print("\nAdam (continual)...")
        result = run_continual(
            tasks, device, torch.optim.Adam, {'lr': 0.01},
            name="Adam", accumulate=False, verbose=False
        )
        all_results['adam'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
        
        # Continual Adam with accumulation
        print("Continual Adam (add)...")
        result = run_continual(
            tasks, device, ContinualAdam, {'lr': 0.01, 'accumulation_mode': 'add'},
            name="ContAdam", accumulate=True, verbose=False
        )
        all_results['continual_adam'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
        
        # Continual Adam with max accumulation
        print("Continual Adam (max)...")
        result = run_continual(
            tasks, device, ContinualAdam, {'lr': 0.01, 'accumulation_mode': 'max'},
            name="ContAdam-max", accumulate=True, verbose=False
        )
        all_results['continual_adam_max'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
        
        # Continual Adam with weighted accumulation
        print("Continual Adam (weighted)...")
        result = run_continual(
            tasks, device, ContinualAdam, {'lr': 0.01, 'accumulation_mode': 'weighted'},
            name="ContAdam-wt", accumulate=True, verbose=False
        )
        all_results['continual_adam_weighted'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
        
        # SGD baseline
        print("SGD (continual)...")
        result = run_continual(
            tasks, device, torch.optim.SGD, {'lr': 0.01},
            name="SGD", accumulate=False, verbose=False
        )
        all_results['sgd'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
        
        # Joint training (upper bound)
        print("Joint Adam...")
        result = train_joint(
            tasks, device, torch.optim.Adam, {'lr': 0.01},
            name="Joint Adam", verbose=False
        )
        all_results['joint_adam'].append(result)
        print(f"  Single: {result['avg']*100:.1f}%, Multi: {result['avg_multi']*100:.1f}%")
    
    # Aggregate results
    results = {}
    for method, runs in all_results.items():
        avgs = [r['avg'] for r in runs]
        avgs_multi = [r['avg_multi'] for r in runs]
        results[method] = {
            'avg': np.mean(avgs),
            'avg_std': np.std(avgs),
            'avg_multi': np.mean(avgs_multi),
            'avg_multi_std': np.std(avgs_multi),
            'final': runs[-1]['final'],  # Use last run for plotting
            'final_multi': runs[-1]['final_multi'],
        }
    
    # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = ['sgd', 'adam', 'continual_adam', 'continual_adam_max', 
               'continual_adam_weighted', 'joint_adam']
    colors = {'sgd': 'red', 'adam': 'purple', 'continual_adam': 'blue', 
              'continual_adam_max': 'green', 'continual_adam_weighted': 'cyan',
              'joint_adam': 'orange'}
    labels = {'sgd': 'SGD', 'adam': 'Adam', 'continual_adam': 'Cont. Adam (add)',
              'continual_adam_max': 'Cont. Adam (max)', 
              'continual_adam_weighted': 'Cont. Adam (wt)',
              'joint_adam': 'Joint Adam'}
    
    # Plot 1: Final single-head accuracies
    ax = axes[0]
    x = np.arange(5)
    width = 0.15
    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['final']], width,
               label=f"{labels[method]} ({results[method]['avg']*100:.1f}%)",
               color=colors[method], alpha=0.7)
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Single-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Final multi-head accuracies
    ax = axes[1]
    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, [a*100 for a in results[method]['final_multi']], width,
               label=f"{labels[method]} ({results[method]['avg_multi']*100:.1f}%)",
               color=colors[method], alpha=0.7)
    ax.set_xlabel('Task')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Final Task Accuracies (Multi-head)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T{i+1}' for i in range(5)])
    ax.legend(fontsize=7)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Summary with error bars
    ax = axes[2]
    method_names = [labels[m] for m in methods]
    avgs_single = [results[m]['avg']*100 for m in methods]
    avgs_multi = [results[m]['avg_multi']*100 for m in methods]
    stds_single = [results[m]['avg_std']*100 for m in methods]
    stds_multi = [results[m]['avg_multi_std']*100 for m in methods]
    bar_colors = [colors[m] for m in methods]
    
    x_m = np.arange(len(methods))
    ax.bar(x_m - 0.2, avgs_single, 0.35, yerr=stds_single, capsize=3,
           color=bar_colors, alpha=0.4, label='Single-head', hatch='///')
    bars = ax.bar(x_m + 0.2, avgs_multi, 0.35, yerr=stds_multi, capsize=3,
                  color=bar_colors, alpha=0.8, label='Multi-head')
    
    ax.set_xticks(x_m)
    ax.set_xticklabels([m.replace(' ', '\n') for m in method_names], fontsize=8)
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title(f'Summary (mean ± std over {num_seeds} seeds)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val, std in zip(bars, avgs_multi, stds_multi):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('continual_adam.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved to continual_adam.png")
    
    # Summary
    print("\n" + "="*70)
    print(f"SUMMARY (mean ± std over {num_seeds} seeds)")
    print("="*70)
    print(f"{'Method':<22} {'Single-head':<18} {'Multi-head':<18}")
    print("-"*60)
    for method in methods:
        r = results[method]
        single = f"{r['avg']*100:.1f} ± {r['avg_std']*100:.1f}%"
        multi = f"{r['avg_multi']*100:.1f} ± {r['avg_multi_std']*100:.1f}%"
        print(f"{labels[method]:<22} {single:<18} {multi:<18}")
