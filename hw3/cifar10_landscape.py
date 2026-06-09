import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Optional, Tuple, Callable

def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters() if p.requires_grad])

def set_flat_params(model: nn.Module, flat_params: torch.Tensor) -> None:
    idx = 0
    for p in model.parameters():
        if p.requires_grad:
            numel = p.numel()
            p.data = flat_params[idx:idx + numel].view(p.shape).to(p.device)
            idx += numel

def normalize_vector(v: torch.Tensor, norm: float = 1.0) -> torch.Tensor:
    return v / torch.norm(v) * norm

def orthogonalize(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    proj = (torch.dot(v2, v1) / torch.dot(v1, v1)) * v1
    return v2 - proj

def compute_loss(model: nn.Module, dataloader: DataLoader,
                 loss_fn: Callable, device: torch.device,
                 max_batches: Optional[int] = None) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
    return total_loss / total_samples


def plot_loss_landscape(model: nn.Module,
                        dataloader: DataLoader,
                        loss_fn: Callable,
                        device: torch.device,
                        alpha_range: Tuple[float, float] = (-1.0, 1.0),
                        beta_range: Tuple[float, float] = (-1.0, 1.0),
                        steps: int = 30,
                        direction_scale: float = 0.1,
                        method: str = 'random',
                        alpha_direction: Optional[torch.Tensor] = None,
                        beta_direction: Optional[torch.Tensor] = None,
                        orthogonalize_dirs: bool = True,
                        show_plot: bool = True,
                        save_path: Optional[str] = None,
                        max_eval_batches: Optional[int] = None,
                        seed: Optional[int] = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model.to(device)
    model.eval()

    theta0 = get_flat_params(model).detach().to(device)
    norm_theta0 = torch.norm(theta0)

    if alpha_direction is None or beta_direction is None:
        if method == 'random':
            d1 = torch.randn_like(theta0).to(device)
            d2 = torch.randn_like(theta0).to(device)
            target_norm = direction_scale * norm_theta0
            d1 = normalize_vector(d1, target_norm)
            d2 = normalize_vector(d2, target_norm)
            if orthogonalize_dirs:
                d2 = orthogonalize(d1, d2)
                d2 = normalize_vector(d2, target_norm)
        else:
            raise ValueError
    else:
        d1 = alpha_direction.to(device)
        d2 = beta_direction.to(device)
        if d1.shape != theta0.shape or d2.shape != theta0.shape:
            raise ValueError("方向向量的形状必须与扁平化参数形状一致")

    alpha_vals = np.linspace(alpha_range[0], alpha_range[1], steps)
    beta_vals = np.linspace(beta_range[0], beta_range[1], steps)
    loss_grid = np.zeros((steps, steps))

    original_flat = theta0.clone()

    for i, alpha in enumerate(tqdm(alpha_vals, desc="calculating")):
        for j, beta in enumerate(beta_vals):
            theta_new = theta0 + alpha * d1 + beta * d2
            set_flat_params(model, theta_new)
            loss_val = compute_loss(model, dataloader, loss_fn, device,
                                    max_batches=max_eval_batches)
            loss_grid[i, j] = loss_val

    set_flat_params(model, original_flat)

    if show_plot or save_path:
        plt.figure(figsize=(10, 8))
        contour = plt.contourf(beta_vals, alpha_vals, loss_grid, levels=50, cmap='viridis')
        plt.colorbar(contour, label='Loss')
        plt.xlabel('Beta direction coefficient')
        plt.ylabel('Alpha direction coefficient')
        plt.title('Loss Landscape (Contour)')
        plt.plot(0, 0, 'r*', markersize=10, label='Initial parameters')
        plt.legend()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()

    return loss_grid, alpha_vals, beta_vals

if __name__ == "__main__":
    from CIFAR10_model import CIFAR10Res
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    model_path = "./models/best_model.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CIFAR10Res(input_channels=3, classes=10, res_config=None)
    model.load_model(model_path)
    model.to(device)
    model.eval()

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    loss_grid, alphas, betas = plot_loss_landscape(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        alpha_range=(-0.5, 0.5),       # 系数范围
        beta_range=(-0.5, 0.5),
        steps=20,                      # 20x20 网格
        direction_scale=0.2,           # 扰动幅度
        method='random',
        orthogonalize_dirs=True,
        show_plot=True,
        save_path='cifar10_loss_landscape.png',
        seed=42
    )