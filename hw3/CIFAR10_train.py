import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import swanlab
import time
import os
from itertools import product
from CIFAR10_model import CIFAR10Res

def get_dataloaders(batch_size=128, num_workers=2, val_split=0.2):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    full_train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    num_train = len(full_train_dataset)
    num_val = int(num_train * val_split)
    num_train = num_train - num_val
    train_subset, val_subset = random_split(full_train_dataset, [num_train, num_val])

    full_train_dataset_no_aug = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_test)
    val_dataset = Subset(full_train_dataset_no_aug, val_subset.indices)
    train_dataset = Subset(full_train_dataset, train_subset.indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader

def get_loss_fn(name):
    if name == 'ce':
        return nn.CrossEntropyLoss()
    elif name == 'ce1e-1':
        return nn.CrossEntropyLoss(label_smoothing=0.1)

def train_single_run(res_cfg, loss_name, act_name, run_idx, train_loader, test_loader, max_epochs=50, patience=6):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    model = CIFAR10Res(input_channels=3, classes=10, res_config=res_cfg, activation_name=act_name).to(device)
    criterion = get_loss_fn(loss_name).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    run = swanlab.init(
        project="CIFAR10_ResNet_GridSearch",
        experiment_name=f"Run_{run_idx}_{loss_name}_{act_name}",
        config={
            "res_config": res_cfg,
            "loss_function": loss_name,
            "activation": act_name,
            "max_epochs": max_epochs,
            "patience": patience,
            "optimizer": "Adam"
        }
    )

    best_val_acc = 0.0
    trigger_times = 0
    best_model_state = None
    start_time = time.time()

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(targets).sum().item()
            
        scheduler.step()
        
        train_loss /= len(train_loader)
        train_accuracy = train_correct / (len(train_loader) * train_loader.batch_size)

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        val_acc = correct / total
        val_loss /= len(test_loader)

        swanlab.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            trigger_times = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print(f"early stop at Epoch {epoch+1}")
                break

    total_train_time = time.time() - start_time

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()

    os.makedirs("./saved_models", exist_ok=True)
    save_path = f"./saved_models/model_run_{run_idx}.pth"
    model.save_model(save_path)

    num_params = sum(p.numel() for p in model.parameters())

    swanlab.log({
        "final_val_accuracy": best_val_acc,
        "total_train_time_sec": total_train_time,
        "num_parameters": num_params
    })
    swanlab.finish()

    return best_val_acc, total_train_time, num_params

if __name__ == "__main__":
    """
    res_config_list = [
        [{'in_channels': 16, 'out_channels': 32, 'stride': 2},
         {'in_channels': 32, 'out_channels': 64, 'stride': 2},
         {'in_channels': 64, 'out_channels': 128, 'stride': 1},
         {'in_channels': 128, 'out_channels': 128, 'stride': 1}],
        [{'in_channels': 16, 'out_channels': 32, 'stride': 2},
         {'in_channels': 32, 'out_channels': 64, 'stride': 1},
         {'in_channels': 64, 'out_channels': 128, 'stride': 2},
         {'in_channels': 128, 'out_channels': 128, 'stride': 1}],
        [{'in_channels': 16, 'out_channels': 32, 'stride': 2},
         {'in_channels': 32, 'out_channels': 64, 'stride': 2},
         {'in_channels': 64, 'out_channels': 128, 'stride': 2},
         {'in_channels': 128, 'out_channels': 256, 'stride': 1}],
         [{'in_channels': 16, 'out_channels': 32, 'stride': 1},
         {'in_channels': 32, 'out_channels': 64, 'stride': 2},
         {'in_channels': 64, 'out_channels': 128, 'stride': 2},
         {'in_channels': 128, 'out_channels': 128, 'stride': 1}],
         [{'in_channels': 16, 'out_channels': 32, 'stride': 1},
         {'in_channels': 32, 'out_channels': 64, 'stride': 1},
         {'in_channels': 64, 'out_channels': 128, 'stride': 2},
         {'in_channels': 128, 'out_channels': 128, 'stride': 2}],
         [{'in_channels': 8, 'out_channels': 16, 'stride': 1},
         {'in_channels': 16, 'out_channels': 32, 'stride': 2},
         {'in_channels': 32, 'out_channels': 64, 'stride': 2},
         {'in_channels': 64, 'out_channels': 64, 'stride': 1}],
         [{'in_channels':32, 'out_channels': 64, 'stride': 1},
         {'in_channels': 64, 'out_channels': 128, 'stride': 2},
         {'in_channels': 128, 'out_channels': 256, 'stride': 2},
         {'in_channels': 256, 'out_channels': 256, 'stride': 1}],
        [{'in_channels': 16, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 48, 'stride': 2},
        {'in_channels': 48, 'out_channels': 48, 'stride': 1},
        {'in_channels': 48, 'out_channels': 64, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 128, 'stride': 1}],
        [{'in_channels': 16, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 48, 'stride': 2},
        {'in_channels': 48, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 128, 'stride': 1}],
        [{'in_channels': 16, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 48, 'stride': 2},
        {'in_channels': 48, 'out_channels': 64, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 128, 'stride': 1}],
        [{'in_channels': 8, 'out_channels': 16, 'stride': 1},
        {'in_channels': 16, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 32, 'stride': 1},
        {'in_channels': 32, 'out_channels': 64, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 64, 'stride': 1},
        {'in_channels': 64, 'out_channels': 96, 'stride': 1}]
    ]"""
    res_config_list = [
    [{'in_channels': 8, 'out_channels': 16, 'stride': 1},
    {'in_channels': 16, 'out_channels': 24, 'stride': 1},
    {'in_channels': 24, 'out_channels': 24, 'stride': 1},
    {'in_channels': 24, 'out_channels': 32, 'stride': 2},
    {'in_channels': 32, 'out_channels': 32, 'stride': 1},
    {'in_channels': 32, 'out_channels': 32, 'stride': 1},
    {'in_channels': 32, 'out_channels': 32, 'stride': 1},
    {'in_channels': 32, 'out_channels': 32, 'stride': 2},
    {'in_channels': 32, 'out_channels': 32, 'stride': 1},
    {'in_channels': 32, 'out_channels': 48, 'stride': 1},
    {'in_channels': 48, 'out_channels': 64, 'stride': 1},
    {'in_channels': 64, 'out_channels': 64, 'stride': 1},
    {'in_channels': 64, 'out_channels': 64, 'stride': 1},
    {'in_channels': 64, 'out_channels': 128, 'stride': 1},]]
    loss_function = ['ce', 'ce1e-1']
    activation_function = ['relu', 'gelu']

    grid = list(product(res_config_list, loss_function, activation_function))
    train_loader, test_loader, _ = get_dataloaders(batch_size=128, num_workers=2)

    summary_results = []
    for idx, (res_cfg, loss_name, act_name) in enumerate(grid, 1):
        try:
            val_acc, train_time, params = train_single_run(
                res_cfg=res_cfg,
                loss_name=loss_name,
                act_name=act_name,
                run_idx=idx,
                train_loader=train_loader,
                test_loader=test_loader,
                max_epochs=50,
                patience=6
            )
            summary_results.append({
                "run": idx, "loss": loss_name, "activation": act_name,
                "best_val_acc": val_acc, "time": train_time, "params": params
            })
        except Exception as e:
            print(f"Run {idx} error: {e}")
            swanlab.finish()
            continue

    print("\n" + "="*80)
    print(f"{'Run':<5} | {'Loss':<5} | {'Activation':<10} | {'Best Val Acc':<15} | {'Time(s)':<10} | {'Params':<10}")
    print("-" * 80)
    for r in summary_results:
        print(f"{r['run']:<5} | {r['loss']:<5} | {r['activation']:<10} | {r['best_val_acc']:<15.4f} | {r['time']:<10.1f} | {r['params']:<10,}")
    print("="*80)