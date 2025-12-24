"""
Neural network architectures for MNIST classification.

Provides:
- SimpleMLP: Multi-layer perceptron
- LeNet: Classic LeNet-5 convolutional network
- ResNetMNIST: Small ResNet adapted for 28x28 grayscale images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMLP(nn.Module):
    """
    Simple Multi-Layer Perceptron for MNIST classification.
    
    Architecture: 784 -> hidden_sizes -> num_classes
    Default: 784 -> 400 -> 200 -> 10
    """
    
    def __init__(self, hidden_sizes: list[int] = None, num_classes: int = 10):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [400, 200]
        
        layers = []
        in_size = 784
        
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        
        layers.append(nn.Linear(in_size, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


class LeNet(nn.Module):
    """
    LeNet-5 architecture adapted for MNIST.
    
    Classic convolutional architecture from LeCun et al.
    Input: 1x28x28 -> Output: num_classes logits
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure 4D input [batch, channels, height, width]
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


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


class ResNetMNIST(nn.Module):
    """
    Small ResNet adapted for MNIST (28x28 grayscale).
    
    Architecture:
    - Initial 3x3 conv (no striding, unlike ImageNet ResNet)
    - 3 residual stages with 2 blocks each
    - Global average pooling + linear classifier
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
        self.fc = nn.Linear(64, num_classes)
    
    def _make_layer(self, out_channels: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def get_model(model_name: str, device: torch.device = None) -> nn.Module:
    """
    Factory function to create models by name.
    
    Args:
        model_name: One of 'mlp', 'lenet', 'resnet'
        device: Optional device to move model to
    
    Returns:
        Initialized model
    """
    models = {
        'mlp': SimpleMLP,
        'lenet': LeNet,
        'resnet': ResNetMNIST,
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models.keys())}")
    
    model = models[model_name]()
    
    if device is not None:
        model = model.to(device)
    
    return model

