#############################################
#                  Setup                    #
#############################################

import os
import sys
import time
with open(sys.argv[0], encoding="utf-8") as f:
    code = f.read()
from math import ceil

import torch
from torch import nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from pathlib import Path

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

#############################################
#              Device Detection             #
#############################################

def get_device() -> torch.device:
    """Get the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def synchronize_device(device: torch.device):
    """Synchronize the given device."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

def empty_cache(device: torch.device):
    """Empty cache for the given device."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

def device_sleep(device: torch.device, ns: int = 1000000000):
    """Sleep/pause for the device (CUDA only, no-op for others)."""
    if device.type == "cuda":
        torch.cuda._sleep(ns)

# Global device
DEVICE = get_device()

def maybe_compile(fn=None, **kwargs):
    """Conditionally apply torch.compile - only on CUDA."""
    def decorator(func):
        if DEVICE.type == "cuda":
            return torch.compile(func, **kwargs)
        return func
    if fn is not None:
        return decorator(fn)
    return decorator

#############################################
#               Muon optimizer              #
#############################################

@maybe_compile(fullgraph=True)
def _zeropower_via_newtonschulz5(
    gradients_4d: list[torch.half],
    filter_meta_data: list[tuple],
    max_D: int,
    max_K: int,
    current_step: int,
    total_steps: int,
) -> list[torch.half]:
    a, b, c = (3.4576, -4.7391, 2.0843)
    eps_stable = 1e-05
    eps_gms = 1e-05
    progress_ratio = current_step / max(1, total_steps)

    initial_target_mag = 0.5012
    final_target_mag = 0.0786
    target_magnitude = (
        initial_target_mag * (1 - progress_ratio) + final_target_mag * progress_ratio
    )

    # Use stack instead of pre-allocated tensor for better performance
    if not filter_meta_data:
        return gradients_4d

    grad_list = []
    for meta in filter_meta_data:
        original_shape, reshaped_D, reshaped_K, list_idx = meta
        grad_to_orthogonalize = gradients_4d[list_idx]
        g_reshaped = grad_to_orthogonalize.reshape(reshaped_D, reshaped_K)
        padding_dims = (0, max_K - reshaped_K, 0, max_D - reshaped_D)
        g_padded = F.pad(g_reshaped, padding_dims, "constant", 0)
        grad_list.append(g_padded)

    if not grad_list:
        return gradients_4d

    X = torch.stack(grad_list)
    
    # Fuse normalization operations for better performance
    current_batch_mags = X.norm(dim=(1, 2), keepdim=True)
    scale_factor = target_magnitude / (current_batch_mags + eps_gms)
    X = X * scale_factor
    
    X_norm = X.norm(dim=(1, 2), keepdim=True)
    X = X / (X_norm + eps_stable)
    
    transposed = False
    if X.size(1) > X.size(2):
        X = X.transpose(1, 2)
        transposed = True
    
    # Unroll the loop for better performance
    A = X @ X.transpose(1, 2)
    B = b * A + c * (A @ A)
    X = a * X + B @ X
    
    A = X @ X.transpose(1, 2)
    B = b * A + c * (A @ A)
    X = a * X + B @ X
    
    A = X @ X.transpose(1, 2)
    B = b * A + c * (A @ A)
    X = a * X + B @ X
    
    if transposed:
        X = X.transpose(1, 2)
        
    final_orthogonalized_grads_list = [None] * len(gradients_4d)
    for i, meta in enumerate(filter_meta_data):
        original_shape, reshaped_D, reshaped_K, list_idx = meta
        orthogonalized_g_padded = X[i]
        orthogonalized_g_reshaped = orthogonalized_g_padded[:reshaped_D, :reshaped_K]
        final_orthogonalized_grads_list[list_idx] = orthogonalized_g_reshaped.view(
            original_shape
        )
    return final_orthogonalized_grads_list


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=0.08,
        momentum=0.88,
        nesterov=True,
        norm_freq=1,
        total_train_steps=None,
        weight_decay=0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            norm_freq=norm_freq,
            total_train_steps=total_train_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
        self.step_count = 0
        self.last_norm_step = 0
        self.total_train_steps = total_train_steps
        self.filter_params_meta = []
        self.max_D, self.max_K = (0, 0)
        for group in self.param_groups:
            for p in group["params"]:
                if len(p.shape) == 4 and p.requires_grad:
                    reshaped_D = p.shape[0]
                    reshaped_K = p.data.numel() // p.shape[0]
                    self.filter_params_meta.append(
                        {
                            "param": p,
                            "original_shape": p.data.shape,
                            "reshaped_dims": (reshaped_D, reshaped_K),
                        }
                    )
                    self.max_D = max(self.max_D, reshaped_D)
                    self.max_K = max(self.max_K, reshaped_K)
        self.max_D = max(1, self.max_D)
        self.max_K = (
            (max(1, self.max_K) + 15) // 16 * 16
        )
        self.current_grad_norms = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        group = self.param_groups[0]
        progress = self.step_count / self.total_train_steps
        group["norm_freq"] = 2 + int(15 * progress)
        # Prepare momentum buffers and track meta data
        filter_params_with_grad = []
        filter_meta_for_current_step = []
        momentum_buffers = [] if group["momentum_buffer_dtype"] == torch.half else None

        for p_meta in self.filter_params_meta:
            p = p_meta["param"]
            if p.grad is not None:
                filter_params_with_grad.append(p)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad,
                        dtype=group["momentum_buffer_dtype"],
                        memory_format=torch.preserve_format)
                if momentum_buffers is not None:
                    momentum_buffers.append(state["momentum_buffer"])
                filter_meta_for_current_step.append((
                    p_meta["original_shape"],
                    p_meta["reshaped_dims"][0],
                    p_meta["reshaped_dims"][1],
                    len(filter_params_with_grad) - 1  # Index in filter_params_with_grad
                ))

        if not filter_params_with_grad:
            return

        # Apply momentum and add gradients
        if momentum_buffers is not None:
            torch._foreach_mul_(momentum_buffers, group["momentum"])
            grad_casts = [g.to(mb.dtype) for g, mb in zip([p.grad for p in filter_params_with_grad], momentum_buffers)]
            torch._foreach_add_(momentum_buffers, grad_casts)
        else:
            momentum_buffers = [p.grad for p in filter_params_with_grad]

        if group["nesterov"]:
            nesterov_grads = torch._foreach_add(
                [p.grad for p in filter_params_with_grad], momentum_buffers, alpha=group["momentum"])
        else:
            nesterov_grads = momentum_buffers

        do_norm_scaling = (self.step_count - self.last_norm_step >= group["norm_freq"])
        if do_norm_scaling:
            self.last_norm_step = self.step_count
            self.current_grad_norms = torch._foreach_norm(filter_params_with_grad)
            scale_factors = [
                (len(p.data) ** 0.5 / (n + 1e-07)).to(p.data.dtype)
                for p, n in zip(filter_params_with_grad, self.current_grad_norms)]

        final_orthogonalized_grads = _zeropower_via_newtonschulz5(
            nesterov_grads,
            filter_meta_for_current_step,
            self.max_D,
            self.max_K,
            self.step_count,
            self.total_train_steps,
        )

        # Apply updates in a single fused operation when possible
        if do_norm_scaling:
            # Scale gradients first
            torch._foreach_mul_(filter_params_with_grad, scale_factors)
            # Then apply the orthogonalized updates
            torch._foreach_add_(
                filter_params_with_grad,
                final_orthogonalized_grads,
                alpha=-group["lr"])
        else:
            # Apply optimizer step directly
            torch._foreach_add_(
                filter_params_with_grad,
                final_orthogonalized_grads,
                alpha=-group["lr"])

        # Apply weight decay in a fused operation
        weight_decay_factor = 1 - group["lr"] * group["weight_decay"]
        if weight_decay_factor != 1.0:
            torch._foreach_mul_(filter_params_with_grad, weight_decay_factor)

    def zero_grad(self, set_to_none: bool = True):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        if p.grad.grad_fn is not None:
                            p.grad.detach_()
                        else:
                            p.grad.requires_grad_(False)
                        p.grad.zero_()

#############################################
#                DataLoader                 #
#############################################

CIFAR_MEAN = torch.tensor((0.4914, 0.4822, 0.4465), dtype=torch.half)
CIFAR_STD = torch.tensor((0.247, 0.2435, 0.2616), dtype=torch.half)

@maybe_compile()
def batch_color_jitter(inputs, brightness_range: float, contrast_range: float):
    B = inputs.shape[0]
    device = inputs.device
    dtype = inputs.dtype
    brightness_shift = (
        torch.rand(B, 1, 1, 1, device=device, dtype=dtype) * 2 - 1
    ) * brightness_range
    contrast_scale = (
        torch.rand(B, 1, 1, 1, device=device, dtype=dtype) * 2 - 1
    ) * contrast_range + 1
    inputs = inputs + brightness_shift
    inputs = inputs * contrast_scale
    return inputs

@maybe_compile()
def batch_flip_lr(inputs):
    flip_mask = (torch.rand(len(inputs), device=inputs.device) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip_mask, inputs.flip(-1), inputs)

@maybe_compile()
def batch_crop(images, crop_size):
    B, C, H_padded, W_padded = images.shape
    r = (H_padded - crop_size) // 2
    y_offsets = (torch.rand(B, device=images.device) * (2 * r + 1)).long()
    x_offsets = (torch.rand(B, device=images.device) * (2 * r + 1)).long()
    base_y_coords = torch.arange(crop_size, device=images.device).view(
        1, 1, crop_size, 1
    )
    base_x_coords = torch.arange(crop_size, device=images.device).view(
        1, 1, 1, crop_size
    )
    y_start_coords_expanded = y_offsets.view(B, 1, 1, 1)
    x_start_coords_expanded = x_offsets.view(B, 1, 1, 1)
    y_indices = y_start_coords_expanded + base_y_coords
    y_indices = y_indices.expand(B, C, crop_size, crop_size)
    x_indices = x_start_coords_expanded + base_x_coords
    x_indices = x_indices.expand(B, C, crop_size, crop_size)
    batch_indices = (
        torch.arange(B, device=images.device).view(B, 1, 1, 1).expand_as(y_indices)
    )
    channel_indices = (
        torch.arange(C, device=images.device).view(1, C, 1, 1).expand_as(y_indices)
    )
    cropped_images = images[batch_indices, channel_indices, y_indices, x_indices]
    return cropped_images

class CifarLoader:
    def __init__(self, path, train=True, batch_size=500, aug=None, subset_indices=None, device=None):
        if device is None:
            device = DEVICE
        self.device = device
        
        data_path = os.path.join(path, "train.pt" if train else "test.pt")
        if not os.path.exists(data_path):
            dset = torchvision.datasets.CIFAR10(path, download=True, train=train)
            images = torch.tensor(dset.data)
            labels = torch.tensor(dset.targets)
            torch.save({"images": images, "labels": labels, "classes": dset.classes}, data_path)
        data = torch.load(data_path, map_location=device, weights_only=True)
        self.images, self.labels, self.classes = (
            data["images"],
            data["labels"],
            data["classes"],
        )
        
        # Apply subset if specified
        if subset_indices is not None:
            self.images = self.images[subset_indices]
            self.labels = self.labels[subset_indices]
        
        self.images = (self.images.half() / 255).permute(0, 3, 1, 2)
        # Only use channels_last on CUDA for better performance
        if device.type == "cuda":
            self.images = self.images.to(memory_format=torch.channels_last)
        self.normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)
        self.proc_images = {}
        self.epoch = 0
        self.aug = aug or {}
        self.batch_size = batch_size
        self.drop_last = train
        self.shuffle = train
        # Pre-allocate indices tensor for better performance
        self._indices = torch.empty(len(self.images), dtype=torch.long, device=device)

    def __len__(self):
        return (
            len(self.images) // self.batch_size
            if self.drop_last
            else ceil(len(self.images) / self.batch_size)
        )

    def __iter__(self):

        if self.epoch == 0:
            images = self.proc_images["norm"] = self.normalize(self.images)
            # Pre-flip images in order to do every-other epoch flipping scheme
            if self.aug.get("flip", False):
                images = self.proc_images["flip"] = batch_flip_lr(images)
            # Pre-pad images to save time when doing random translation
            pad = self.aug.get("translate", 0)
            if pad > 0:
                self.proc_images["pad"] = F.pad(images, (pad,)*4, "reflect")

        if self.aug.get("translate", 0) > 0:
            images = batch_crop(self.proc_images["pad"], self.images.shape[-2])
        elif self.aug.get("flip", False):
            images = self.proc_images["flip"]
        else:
            images = self.proc_images["norm"]
        # Flip all images together every other epoch. This increases diversity relative to random flipping
        if self.aug.get("flip", False):
            if self.epoch % 2 == 1:
                images = images.flip(-1)

        color_jitter_config = self.aug.get("color_jitter", {"enabled": False})
        if color_jitter_config.get("enabled", False):
            brightness = color_jitter_config.get("brightness_range", 0.1)
            contrast = color_jitter_config.get("contrast_range", 0.1)
            images = batch_color_jitter(images, brightness, contrast)

        self.epoch += 1

        if self.shuffle:
            torch.randperm(len(self._indices), out=self._indices)
            indices = self._indices
        else:
            indices = torch.arange(len(self.images), device=self.images.device)
        for i in range(len(self)):
            idxs = indices[i * self.batch_size : (i + 1) * self.batch_size]
            yield (images[idxs], self.labels[idxs])

#############################################
#            Network Definition             #
#############################################

class BatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.5566, eps=1e-12):
        super().__init__(num_features, eps=eps, momentum=1-momentum)
        self.weight.requires_grad = False
        # Note that PyTorch already initializes the weights to one and bias to zero

class Conv(nn.Conv2d):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        w = self.weight.data
        torch.nn.init.dirac_(w[:w.size(1)])

class ConvGroup(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = Conv(channels_in,  channels_out)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = BatchNorm(channels_out)
        self.conv2 = Conv(channels_out, channels_out)
        self.norm2 = BatchNorm(channels_out)
        self.activ = nn.SiLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.norm1(x)
        x = self.activ(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.activ(x)
        return x

class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = dict(block1=64, block2=256, block3=256)
        whiten_kernel_size = 2
        whiten_width = 2 * 3 * whiten_kernel_size**2
        self.whiten = nn.Conv2d(
            3, whiten_width, whiten_kernel_size, padding=0, bias=True
        )
        self.whiten.weight.requires_grad = False
        self.layers = nn.Sequential(
            nn.GELU(),
            ConvGroup(whiten_width,     widths["block1"]),
            ConvGroup(widths["block1"], widths["block2"]),
            ConvGroup(widths["block2"], widths["block3"]),
            nn.MaxPool2d(3),
        )
        self.head = nn.Linear(widths["block3"], 10, bias=False)
        for mod in self.modules():
            mod.half()
        # Note: channels_last is applied conditionally after .to(device) in main

    def reset(self):
        for m in self.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        w = self.head.weight.data
        w.mul_(1.0 / w.std())

    def init_whiten(self, train_images, eps=0.0005):
        c, (h, w) = (train_images.shape[1], self.whiten.weight.shape[2:])
        patches = (
            train_images.unfold(2, h, 1)
            .unfold(3, w, 1)
            .transpose(1, 3)
            .reshape(-1, c, h, w)
            .float()
        )
        patches_flat = patches.view(len(patches), -1)
        # Use more efficient covariance computation with SVD for better numerical stability
        est_patch_covariance = torch.mm(patches_flat.t(), patches_flat) / len(patches_flat)
        U, S, V = torch.svd(est_patch_covariance)
        # More stable inverse square root computation
        inv_sqrt_S = torch.rsqrt(S + eps)
        eigenvectors_scaled = (U * inv_sqrt_S.unsqueeze(0)).T.reshape(-1, c, h, w)
        self.whiten.weight.data[:] = torch.cat(
            (eigenvectors_scaled, -eigenvectors_scaled)
        )

    def forward(self, x, whiten_bias_grad=True):
        # Only use channels_last on CUDA
        if x.device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        b = self.whiten.bias
        x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
        x = self.layers(x)
        x = x.view(len(x), -1).contiguous()
        return self.head(x) / x.size(-1)

############################################
#                 Logging                  #
############################################

def print_columns(columns_list, is_head=False, is_final_entry=False):
    print_string = ""
    for col in columns_list:
        print_string += "|  %s  " % col
    print_string += "|"
    if is_head:
        print("-"*len(print_string))
    print(print_string)
    if is_head or is_final_entry:
        print("-"*len(print_string))

logging_columns_list = ["run   ", "epoch", "train_acc", "val_acc", "tta_val_acc", "time_seconds"]
def print_training_details(variables, is_final_entry):
    formatted = []
    for col in logging_columns_list:
        var = variables.get(col.strip(), None)
        if type(var) in (int, str):
            res = str(var)
        elif type(var) is float:
            res = "{:0.4f}".format(var)
        else:
            assert var is None
            res = ""
        formatted.append(res.rjust(len(col)))
    print_columns(formatted, is_final_entry=is_final_entry)

############################################
#               Evaluation                 #
############################################

def infer(model, loader, tta_level=0):
    def infer_basic(inputs, net):
        return net(inputs).clone()

    def infer_mirror(inputs, net):
        return 0.5 * net(inputs) + 0.5 * net(inputs.flip(-1))

    def _get_tta_logits(model, images_batch, pad):
        batch_size = images_batch.shape[0]
        padded_inputs = F.pad(images_batch, (pad,) * 4, "reflect")
        crop_tl = padded_inputs[:, :, 0:32, 0:32]
        crop_br = padded_inputs[:, :, 2:34, 2:34]
        base_views = torch.cat([images_batch, crop_tl, crop_br], dim=0)
        flipped_views = base_views.flip(-1)
        combined_inputs = torch.cat([base_views, flipped_views], dim=0)
        combined_logits = model(combined_inputs)
        num_views = combined_inputs.shape[0] // batch_size
        reshaped_logits = combined_logits.view(num_views, batch_size, -1)
        averaged_logits = reshaped_logits.mean(dim=0)
        return averaged_logits
    
    # Only compile on CUDA
    if DEVICE.type == "cuda":
        _get_tta_logits = torch.compile(_get_tta_logits, fullgraph=True)

    def tta(model, test_images) -> torch.Tensor:
        with torch.no_grad():
            model.eval()
            B = 2000
            pad = 1
            n = test_images.shape[0]
            all_logits_list = []
            use_channels_last = DEVICE.type == "cuda"
            for inputs_batch in test_images.split(B):
                if use_channels_last:
                    inputs_batch = inputs_batch.contiguous(memory_format=torch.channels_last)
                all_logits_list.append(model(inputs_batch).clone())
            initial_logits = torch.cat(all_logits_list, dim=0)
            probs = F.softmax(initial_logits, dim=1)
            confidences, _ = probs.max(dim=1)
            UNCERTAIN_QUANTILE = 0.25
            k_uncertain = int(n * UNCERTAIN_QUANTILE)
            _, uncertain_indices = torch.topk(
                confidences, k_uncertain, largest=False, sorted=False
            )

            tta_logits_parts = []
            tta_batch_size = 2000
            for i in range(0, k_uncertain, tta_batch_size):
                cur_batch_size = min(tta_batch_size, k_uncertain - i)
                batch_indices = uncertain_indices[i : i + cur_batch_size]
                images_batch = test_images[batch_indices]
                if use_channels_last:
                    images_batch = images_batch.contiguous(memory_format=torch.channels_last)
                logits_batch = _get_tta_logits(model, images_batch, pad)
                tta_logits_parts.append(logits_batch)

            if tta_logits_parts:
                all_tta_logits_for_uncertain = torch.cat(tta_logits_parts, dim=0)
                final_logits = initial_logits.clone()
                final_logits[uncertain_indices] = all_tta_logits_for_uncertain
                return final_logits
            return initial_logits
    
    # Only compile tta on CUDA
    if DEVICE.type == "cuda":
        tta = torch.compile(tta)

    test_images = loader.normalize(loader.images)
    if tta_level < 2:
        model.eval()
        infer_fn = [infer_basic, infer_mirror, None][tta_level]
        with torch.no_grad():
            return torch.cat(
                [infer_fn(inputs, model) for inputs in test_images.split(2000)]
            )
    else:  # tta_level == 2
        return tta(model, test_images)

def evaluate(model, loader, tta_level=0):
    logits = infer(model, loader, tta_level)
    return (logits.argmax(1) == loader.labels).float().mean().item()

############################################
#                Training                  #
############################################

def train_phase(
    model,
    train_loader,
    test_loader,
    total_train_steps,
    whiten_bias_train_steps,
    start_step=0,
    existing_optimizers=None,
    reset_optimizer=False,
    device=None,
):
    """
    Train for a phase. Can continue from existing optimizers or create new ones.
    
    Args:
        model: The model to train
        train_loader: Training data loader
        test_loader: Test data loader  
        total_train_steps: Total steps for this phase
        whiten_bias_train_steps: Steps to train whiten bias
        start_step: Starting step count (for LR schedule)
        existing_optimizers: Tuple of (optimizer1, optimizer2) to continue from
        reset_optimizer: If True, reset optimizer state even if existing_optimizers provided
        device: Device to use (defaults to DEVICE)
    
    Returns:
        Tuple of (val_acc, tta_val_acc, time_seconds, optimizers, final_step)
    """
    if device is None:
        device = DEVICE
    
    training_batch_size = train_loader.batch_size
    bias_lr = 0.0573
    head_lr = 0.5415
    wd = 1.0418e-06 * training_batch_size
    
    filter_params = [
        p for p in model.parameters() if len(p.shape) == 4 and p.requires_grad
    ]
    norm_biases = [
        p for n, p in model.named_parameters() if "norm" in n and p.requires_grad
    ]
    param_configs = [
        dict(params=[model.whiten.bias], lr=bias_lr, weight_decay=wd / bias_lr),
        dict(params=norm_biases, lr=bias_lr, weight_decay=wd / bias_lr),
        dict(params=[model.head.weight], lr=head_lr, weight_decay=wd / head_lr),
    ]
    
    if existing_optimizers is not None and not reset_optimizer:
        optimizer1, optimizer2 = existing_optimizers
        # Update total_train_steps for Muon
        optimizer2.total_train_steps = total_train_steps + start_step
    else:
        # fused=True only works on CUDA
        use_fused = device.type == "cuda"
        optimizer1 = torch.optim.SGD(
            param_configs, momentum=0.825, nesterov=True, fused=use_fused
        )
        optimizer2 = Muon(
            filter_params,
            lr=0.205,
            momentum=0.655,
            nesterov=True,
            norm_freq=4,
            total_train_steps=total_train_steps + start_step,
            weight_decay=wd,
        )
        optimizer2.param_groups[0]["momentum_buffer_dtype"] = torch.half
        optimizer2.step_count = start_step
    
    optimizers = [optimizer1, optimizer2]
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    
    # Cross-platform timing
    time_seconds = 0.0
    _timer_start = 0.0
    
    def start_timer():
        nonlocal _timer_start
        synchronize_device(device)
        _timer_start = time.perf_counter()
    
    def stop_timer():
        nonlocal time_seconds
        synchronize_device(device)
        time_seconds += time.perf_counter() - _timer_start

    step = start_step
    start_timer()
    
    # Initialize whitening if at start
    if start_step == 0:
        with torch.no_grad():
            train_images = train_loader.normalize(train_loader.images[:960])
            model.init_whiten(train_images)

    # Precompute LR factors
    total_steps_for_lr = total_train_steps + start_step
    lr_factor1_base = 1.0 / max(1, whiten_bias_train_steps)
    lr_factor2_base = 1.0 / total_steps_for_lr

    # Precompute initial LRs
    lr_factor1_initial = optimizer1.param_groups[0]["initial_lr"]
    lr_factors2_initial = [group["initial_lr"] for group in optimizer1.param_groups[1:] + optimizer2.param_groups]

    # Forward pass function - only compile on CUDA
    def forward_step_impl(inputs, labels, whiten_bias_grad):
        outputs = model(inputs, whiten_bias_grad=whiten_bias_grad)
        loss = F.cross_entropy(outputs, labels, label_smoothing=0.09, reduction="sum")
        return loss
    
    if device.type == "cuda":
        forward_step = torch.compile(forward_step_impl, mode="max-autotune", fullgraph=True)
    else:
        forward_step = forward_step_impl

    # Per-epoch tracking
    epoch_train_losses = []
    epoch_val_accs = []
    
    end_step = start_step + total_train_steps
    for epoch in range(ceil(total_train_steps / len(train_loader))):
        model.train()
        epoch_loss_sum = 0.0
        epoch_samples = 0
        
        for inputs, labels in train_loader:
            whiten_bias_grad = step < whiten_bias_train_steps
            
            loss = forward_step(inputs, labels, whiten_bias_grad)
            loss.backward()
            
            # Track loss (loss is sum, not mean)
            epoch_loss_sum += loss.item()
            epoch_samples += len(labels)

            # Update learning rates
            lr_factor1 = max(0, 1 - step * lr_factor1_base)
            lr_factor2 = max(0, 1 - step * lr_factor2_base)

            optimizer1.param_groups[0]["lr"] = lr_factor1_initial * lr_factor1
            for i, group in enumerate(optimizer1.param_groups[1:] + optimizer2.param_groups):
                group["lr"] = lr_factors2_initial[i] * lr_factor2

            for opt in optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)

            step += 1
            if step >= end_step:
                break
        
        # Record epoch metrics
        epoch_train_losses.append(epoch_loss_sum / max(1, epoch_samples))
        epoch_val_accs.append(evaluate(model, test_loader, tta_level=0))
        
        if step >= end_step:
            break

    # Final evaluation
    tta_val_acc = evaluate(model, test_loader, tta_level=2)
    stop_timer()
    val_acc = evaluate(model, test_loader, tta_level=0)
    
    history = {
        'epoch_train_losses': epoch_train_losses,
        'epoch_val_accs': epoch_val_accs,
    }
    
    return (val_acc, tta_val_acc, time_seconds, optimizers, step, history)


def run_baseline(run, model, device=None):
    """Train on 100% of data from scratch."""
    if device is None:
        device = DEVICE
    
    training_batch_size = 1536
    test_loader = CifarLoader(DATA_DIR, train=False, batch_size=2000, device=device)
    train_loader = CifarLoader(
        DATA_DIR,
        train=True,
        batch_size=training_batch_size,
        aug={
            "flip": True,
            "translate": 2,
            "color_jitter": {
                "enabled": True,
                "brightness_range": 0.1399,
                "contrast_range": 0.1308,
            },
        },
        device=device,
    )
    
    total_train_steps = ceil(7.65 * len(train_loader))
    whiten_bias_train_steps = ceil(0.2 * len(train_loader))
    
    model.reset()
    
    val_acc, tta_val_acc, time_seconds, _, _, history = train_phase(
        model, train_loader, test_loader,
        total_train_steps, whiten_bias_train_steps,
        start_step=0, existing_optimizers=None, reset_optimizer=False,
        device=device,
    )
    
    return (val_acc, tta_val_acc, time_seconds, history)


def run_warmstart(run, model, reset_optimizer=False, device=None):
    """
    Train on 50% of data first, then continue on 100% of data.
    
    Args:
        reset_optimizer: If True, reset optimizer state when switching to 100%
        device: Device to use (defaults to DEVICE)
    """
    if device is None:
        device = DEVICE
    
    training_batch_size = 1536
    
    # Create deterministic split
    torch.manual_seed(42)
    all_indices = torch.randperm(50000)
    half_indices = all_indices[:25000]
    torch.manual_seed(run)  # Reset seed for training randomness
    
    test_loader = CifarLoader(DATA_DIR, train=False, batch_size=2000, device=device)
    
    # Phase 1: Train on 50% of data
    train_loader_50 = CifarLoader(
        DATA_DIR,
        train=True,
        batch_size=training_batch_size,
        aug={
            "flip": True,
            "translate": 2,
            "color_jitter": {
                "enabled": True,
                "brightness_range": 0.1399,
                "contrast_range": 0.1308,
            },
        },
        subset_indices=half_indices,
        device=device,
    )
    
    # Scale training steps proportionally to data size (50% of full)
    total_train_steps_50 = ceil(7.65 * len(train_loader_50))
    whiten_bias_train_steps_50 = ceil(0.2 * len(train_loader_50))
    
    model.reset()
    
    val_acc_50, tta_val_acc_50, time_50, optimizers, final_step, history_50 = train_phase(
        model, train_loader_50, test_loader,
        total_train_steps_50, whiten_bias_train_steps_50,
        start_step=0, existing_optimizers=None, reset_optimizer=False,
        device=device,
    )
    
    print(f"  After 50% training: val_acc={val_acc_50:.4f}, tta_val_acc={tta_val_acc_50:.4f}")
    
    # Phase 2: Continue training on 100% of data
    train_loader_100 = CifarLoader(
        DATA_DIR,
        train=True,
        batch_size=training_batch_size,
        aug={
            "flip": True,
            "translate": 2,
            "color_jitter": {
                "enabled": True,
                "brightness_range": 0.1399,
                "contrast_range": 0.1308,
            },
        },
        device=device,
    )
    
    total_train_steps_100 = ceil(7.65 * len(train_loader_100))
    whiten_bias_train_steps_100 = ceil(0.2 * len(train_loader_100))
    
    val_acc, tta_val_acc, time_100, _, _, history_100 = train_phase(
        model, train_loader_100, test_loader,
        total_train_steps_100, whiten_bias_train_steps_100,
        start_step=final_step,
        existing_optimizers=optimizers if not reset_optimizer else None,
        reset_optimizer=reset_optimizer,
        device=device,
    )
    
    total_time = time_50 + time_100
    
    # Combine histories from both phases
    history = {
        'epoch_train_losses': history_50['epoch_train_losses'] + history_100['epoch_train_losses'],
        'epoch_val_accs': history_50['epoch_val_accs'] + history_100['epoch_val_accs'],
        'phase_boundary': len(history_50['epoch_train_losses']),  # Mark where phase 1 ends
    }
    
    return (val_acc, tta_val_acc, total_time, val_acc_50, tta_val_acc_50, history)


def main_warmup(model, device=None):
    """Warmup run with random data."""
    if device is None:
        device = DEVICE
    
    training_batch_size = 1536
    test_loader = CifarLoader(DATA_DIR, train=False, batch_size=2000, device=device)
    train_loader = CifarLoader(
        DATA_DIR,
        train=True,
        batch_size=training_batch_size,
        aug={
            "flip": True,
            "translate": 2,
            "color_jitter": {
                "enabled": True,
                "brightness_range": 0.1399,
                "contrast_range": 0.1308,
            },
        },
        device=device,
    )
    
    # Randomize data for warmup
    train_loader.labels = torch.randint(
        0, 10, size=(len(train_loader.labels),), device=train_loader.labels.device
    )
    train_loader.images = torch.randn_like(
        train_loader.images, device=train_loader.images.device
    )
    test_loader.labels = torch.randint(
        0, 10, size=(len(test_loader.labels),), device=test_loader.labels.device
    )
    test_loader.images = torch.randn_like(
        test_loader.images, device=test_loader.images.device
    )
    
    total_train_steps = ceil(7.65 * len(train_loader))
    whiten_bias_train_steps = ceil(0.2 * len(train_loader))
    
    model.reset()
    _ = train_phase(
        model, train_loader, test_loader,
        total_train_steps, whiten_bias_train_steps,
        start_step=0, existing_optimizers=None, reset_optimizer=False,
        device=device,
    )


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    print(f"Using device: {DEVICE}")
    
    # channels_last can cause issues with torch.compile on MPS
    if DEVICE.type == "cuda":
        model = CifarNet().to(DEVICE).to(memory_format=torch.channels_last)
        model.compile(mode="max-autotune")
    else:
        # On MPS/CPU, skip channels_last and torch.compile due to compatibility issues
        model = CifarNet().to(DEVICE)
        print("Note: torch.compile and channels_last disabled on non-CUDA device")
    
    print("="*80)
    print("Warmstart Experiment: 50% -> 100% vs Training on 100% from scratch")
    print("="*80)
    
    # Initialize wandb
    wandb_run = None
    use_wandb = WANDB_AVAILABLE and os.environ.get("WANDB_DISABLED", "").lower() != "true"
    if use_wandb:
        wandb_run = wandb.init(
            project="continual-learning",
            name="warmstart-experiment",
            config={
                "experiment": "warmstart",
                "device": str(DEVICE),
                "num_runs": 10,
                "data_split": "50% -> 100%",
            },
        )
        print(f"Wandb run: {wandb_run.url}")
    
    # Warmup
    print("\nWarmup run...")
    main_warmup(model)
    
    num_runs = 3
    
    # Results storage
    baseline_results = []
    warmstart_keep_opt_results = []
    warmstart_reset_opt_results = []
    
    # Per-epoch histories (store last run for plotting)
    baseline_history = None
    warmstart_keep_opt_history = None
    warmstart_reset_opt_history = None
    
    print("\n" + "="*80)
    print(f"Running {num_runs} trials for each condition...")
    print("="*80)
    
    for run in range(num_runs):
        empty_cache(DEVICE)
        synchronize_device(DEVICE)
        device_sleep(DEVICE, int(1000000000))
        
        print(f"\n--- Run {run + 1}/{num_runs} ---")
        
        # Baseline: 100% from scratch
        print("  Baseline (100% from scratch)...")
        val_acc, tta_val_acc, time_s, history = run_baseline(run + 1, model)
        baseline_results.append({
            'val_acc': val_acc, 
            'tta_val_acc': tta_val_acc, 
            'time': time_s
        })
        baseline_history = history  # Keep last run for plotting
        print(f"    val_acc={val_acc:.4f}, tta_val_acc={tta_val_acc:.4f}, time={time_s:.2f}s")
        
        if wandb_run:
            wandb_run.log({
                "run": run + 1,
                "baseline/val_acc": val_acc,
                "baseline/tta_val_acc": tta_val_acc,
                "baseline/time": time_s,
            })
            # Log per-epoch metrics
            for epoch_idx, (loss, acc) in enumerate(zip(history['epoch_train_losses'], history['epoch_val_accs'])):
                wandb_run.log({
                    f"baseline/run_{run+1}/epoch": epoch_idx + 1,
                    f"baseline/run_{run+1}/train_loss": loss,
                    f"baseline/run_{run+1}/val_acc": acc,
                })
        
        # Warmstart with optimizer state kept
        print("  Warmstart (keep optimizer)...")
        val_acc, tta_val_acc, time_s, val_acc_50, tta_val_acc_50, history = run_warmstart(run + 1, model, reset_optimizer=False)
        warmstart_keep_opt_results.append({
            'val_acc': val_acc,
            'tta_val_acc': tta_val_acc,
            'time': time_s,
            'val_acc_50': val_acc_50,
            'tta_val_acc_50': tta_val_acc_50
        })
        warmstart_keep_opt_history = history
        print(f"    val_acc={val_acc:.4f}, tta_val_acc={tta_val_acc:.4f}, time={time_s:.2f}s")
        
        if wandb_run:
            wandb_run.log({
                "run": run + 1,
                "warmstart_keep_opt/val_acc": val_acc,
                "warmstart_keep_opt/tta_val_acc": tta_val_acc,
                "warmstart_keep_opt/time": time_s,
                "warmstart_keep_opt/val_acc_50": val_acc_50,
                "warmstart_keep_opt/tta_val_acc_50": tta_val_acc_50,
            })
            for epoch_idx, (loss, acc) in enumerate(zip(history['epoch_train_losses'], history['epoch_val_accs'])):
                wandb_run.log({
                    f"warmstart_keep_opt/run_{run+1}/epoch": epoch_idx + 1,
                    f"warmstart_keep_opt/run_{run+1}/train_loss": loss,
                    f"warmstart_keep_opt/run_{run+1}/val_acc": acc,
                })
        
        # Warmstart with optimizer reset
        print("  Warmstart (reset optimizer)...")
        val_acc, tta_val_acc, time_s, val_acc_50, tta_val_acc_50, history = run_warmstart(run + 1, model, reset_optimizer=True)
        warmstart_reset_opt_results.append({
            'val_acc': val_acc,
            'tta_val_acc': tta_val_acc,
            'time': time_s,
            'val_acc_50': val_acc_50,
            'tta_val_acc_50': tta_val_acc_50
        })
        warmstart_reset_opt_history = history
        print(f"    val_acc={val_acc:.4f}, tta_val_acc={tta_val_acc:.4f}, time={time_s:.2f}s")
        
        if wandb_run:
            wandb_run.log({
                "run": run + 1,
                "warmstart_reset_opt/val_acc": val_acc,
                "warmstart_reset_opt/tta_val_acc": tta_val_acc,
                "warmstart_reset_opt/time": time_s,
                "warmstart_reset_opt/val_acc_50": val_acc_50,
                "warmstart_reset_opt/tta_val_acc_50": tta_val_acc_50,
            })
            for epoch_idx, (loss, acc) in enumerate(zip(history['epoch_train_losses'], history['epoch_val_accs'])):
                wandb_run.log({
                    f"warmstart_reset_opt/run_{run+1}/epoch": epoch_idx + 1,
                    f"warmstart_reset_opt/run_{run+1}/train_loss": loss,
                    f"warmstart_reset_opt/run_{run+1}/val_acc": acc,
                })
    
    # Summary statistics
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    def compute_stats(results, key):
        vals = torch.tensor([r[key] for r in results])
        return vals.mean().item(), vals.std().item()
    
    print("\nBaseline (100% from scratch):")
    mean, std = compute_stats(baseline_results, 'tta_val_acc')
    print(f"  TTA Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    mean, std = compute_stats(baseline_results, 'val_acc')
    print(f"  Val Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    
    print("\nWarmstart (50% -> 100%, keep optimizer):")
    mean, std = compute_stats(warmstart_keep_opt_results, 'tta_val_acc')
    print(f"  TTA Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    mean, std = compute_stats(warmstart_keep_opt_results, 'val_acc')
    print(f"  Val Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    mean, std = compute_stats(warmstart_keep_opt_results, 'tta_val_acc_50')
    print(f"  After 50% phase TTA: {mean*100:.2f}% ± {std*100:.2f}%")
    
    print("\nWarmstart (50% -> 100%, reset optimizer):")
    mean, std = compute_stats(warmstart_reset_opt_results, 'tta_val_acc')
    print(f"  TTA Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    mean, std = compute_stats(warmstart_reset_opt_results, 'val_acc')
    print(f"  Val Accuracy: {mean*100:.2f}% ± {std*100:.2f}%")
    mean, std = compute_stats(warmstart_reset_opt_results, 'tta_val_acc_50')
    print(f"  After 50% phase TTA: {mean*100:.2f}% ± {std*100:.2f}%")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar plot of final accuracies
    conditions = ['Baseline\n(100% scratch)', 'Warmstart\n(keep opt)', 'Warmstart\n(reset opt)']
    tta_means = [
        compute_stats(baseline_results, 'tta_val_acc')[0] * 100,
        compute_stats(warmstart_keep_opt_results, 'tta_val_acc')[0] * 100,
        compute_stats(warmstart_reset_opt_results, 'tta_val_acc')[0] * 100,
    ]
    tta_stds = [
        compute_stats(baseline_results, 'tta_val_acc')[1] * 100,
        compute_stats(warmstart_keep_opt_results, 'tta_val_acc')[1] * 100,
        compute_stats(warmstart_reset_opt_results, 'tta_val_acc')[1] * 100,
    ]
    
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    bars = axes[0].bar(conditions, tta_means, yerr=tta_stds, capsize=5, color=colors, alpha=0.8)
    axes[0].set_ylabel('TTA Accuracy (%)')
    axes[0].set_title('Final Test Accuracy Comparison')
    axes[0].set_ylim(min(tta_means) - 5, max(tta_means) + 3)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, tta_means, tta_stds):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3,
                     f'{mean:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # Scatter plot of individual runs
    for i, (results, color, label) in enumerate([
        (baseline_results, '#2ecc71', 'Baseline'),
        (warmstart_keep_opt_results, '#3498db', 'Warmstart (keep opt)'),
        (warmstart_reset_opt_results, '#e74c3c', 'Warmstart (reset opt)'),
    ]):
        accs = [r['tta_val_acc'] * 100 for r in results]
        x = [i] * len(accs)
        axes[1].scatter(x, accs, color=color, alpha=0.6, s=100, label=label)
        axes[1].hlines(sum(accs)/len(accs), i-0.2, i+0.2, color=color, linewidth=2)
    
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(['Baseline', 'Keep Opt', 'Reset Opt'])
    axes[1].set_ylabel('TTA Accuracy (%)')
    axes[1].set_title('Individual Run Results')
    axes[1].legend(loc='lower right')
    
    plt.suptitle('Warmstart Experiment: 50% → 100% Training', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = Path(__file__).parent / 'warmstart_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {save_path}")
    plt.close()
    
    # Create training curves plot (from last run)
    if baseline_history and warmstart_keep_opt_history and warmstart_reset_opt_history:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        colors = {'baseline': '#2ecc71', 'keep_opt': '#3498db', 'reset_opt': '#e74c3c'}
        
        # Plot training loss
        epochs_baseline = list(range(1, len(baseline_history['epoch_train_losses']) + 1))
        epochs_warmstart = list(range(1, len(warmstart_keep_opt_history['epoch_train_losses']) + 1))
        
        axes[0].plot(epochs_baseline, baseline_history['epoch_train_losses'], 
                     color=colors['baseline'], label='Baseline (100%)', linewidth=2)
        axes[0].plot(epochs_warmstart, warmstart_keep_opt_history['epoch_train_losses'],
                     color=colors['keep_opt'], label='Warmstart (keep opt)', linewidth=2)
        axes[0].plot(epochs_warmstart, warmstart_reset_opt_history['epoch_train_losses'],
                     color=colors['reset_opt'], label='Warmstart (reset opt)', linewidth=2)
        
        # Mark phase boundary for warmstart
        if 'phase_boundary' in warmstart_keep_opt_history:
            pb = warmstart_keep_opt_history['phase_boundary']
            axes[0].axvline(x=pb, color='gray', linestyle='--', alpha=0.7, label='Phase boundary')
        
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Training Loss')
        axes[0].set_title('Training Loss per Epoch (Last Run)')
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)
        
        # Plot validation accuracy
        axes[1].plot(epochs_baseline, [acc * 100 for acc in baseline_history['epoch_val_accs']], 
                     color=colors['baseline'], label='Baseline (100%)', linewidth=2)
        axes[1].plot(epochs_warmstart, [acc * 100 for acc in warmstart_keep_opt_history['epoch_val_accs']],
                     color=colors['keep_opt'], label='Warmstart (keep opt)', linewidth=2)
        axes[1].plot(epochs_warmstart, [acc * 100 for acc in warmstart_reset_opt_history['epoch_val_accs']],
                     color=colors['reset_opt'], label='Warmstart (reset opt)', linewidth=2)
        
        # Mark phase boundary
        if 'phase_boundary' in warmstart_keep_opt_history:
            pb = warmstart_keep_opt_history['phase_boundary']
            axes[1].axvline(x=pb, color='gray', linestyle='--', alpha=0.7, label='Phase boundary')
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Validation Accuracy (%)')
        axes[1].set_title('Validation Accuracy per Epoch (Last Run)')
        axes[1].legend(loc='lower right')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle('Training Curves: Warmstart vs Baseline', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        curves_path = Path(__file__).parent / 'warmstart_training_curves.png'
        plt.savefig(curves_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to: {curves_path}")
        plt.close()
    else:
        curves_path = None
    
    # Log final summary to wandb
    if wandb_run:
        # Log summary statistics
        wandb_run.summary["baseline/tta_val_acc_mean"] = compute_stats(baseline_results, 'tta_val_acc')[0]
        wandb_run.summary["baseline/tta_val_acc_std"] = compute_stats(baseline_results, 'tta_val_acc')[1]
        wandb_run.summary["warmstart_keep_opt/tta_val_acc_mean"] = compute_stats(warmstart_keep_opt_results, 'tta_val_acc')[0]
        wandb_run.summary["warmstart_keep_opt/tta_val_acc_std"] = compute_stats(warmstart_keep_opt_results, 'tta_val_acc')[1]
        wandb_run.summary["warmstart_reset_opt/tta_val_acc_mean"] = compute_stats(warmstart_reset_opt_results, 'tta_val_acc')[0]
        wandb_run.summary["warmstart_reset_opt/tta_val_acc_std"] = compute_stats(warmstart_reset_opt_results, 'tta_val_acc')[1]
        
        # Log the plots
        wandb_run.log({"results_plot": wandb.Image(str(save_path))})
        if curves_path:
            wandb_run.log({"training_curves_plot": wandb.Image(str(curves_path))})
        
        wandb_run.finish()
        print("Wandb run finished.")

