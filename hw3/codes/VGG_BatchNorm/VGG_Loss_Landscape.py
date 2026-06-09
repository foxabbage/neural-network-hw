import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from vgg import VGG_A
from vgg import VGG_A_BatchNorm # you need to implement this network
from loaders import get_cifar_loader


# This function is used to calculate the accuracy of model classification
def get_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None, device='cpu'):
    model.to(device)
    learning_curve = []
    train_acc_curve = []
    val_acc_curve = []
    max_val_acc = 0.0

    losses_list = []
    grads_list = []

    for epoch in range(epochs_n):
        if scheduler is not None:
            scheduler.step()

        model.train()
        epoch_losses = []
        epoch_grads = []

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            epoch_losses.append(loss.item())
            loss.backward()
            optimizer.step()
            grad = model.classifier[4].weight.grad.clone()
            epoch_grads.append(torch.norm(grad).item())

        avg_loss = np.mean(epoch_losses)
        learning_curve.append(avg_loss)
        losses_list.append(epoch_losses)
        grads_list.append(epoch_grads)

        train_acc = get_accuracy(model, train_loader, device)
        val_acc = get_accuracy(model, val_loader, device)
        train_acc_curve.append(train_acc)
        val_acc_curve.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs_n} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > max_val_acc and best_model_path is not None:
            max_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

    return losses_list, grads_list, learning_curve, train_acc_curve, val_acc_curve


if __name__ == '__main__':
    epo = 25
    lr = 0.001
    seed = 42
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    set_random_seeds(seed, device)

    train_loader = get_cifar_loader(train=True, batch_size=128)
    val_loader = get_cifar_loader(train=False, batch_size=128)
    
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    model = VGG_A()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    losses_no_bn, grads_no_bn, learning_curve_no_bn, train_acc_no_bn, val_acc_no_bn = train(
        model, optimizer, criterion, train_loader, val_loader,
        epochs_n=epo, best_model_path='models/vgg_a_best.pth', device=device
    )

    model_bn = VGG_A_BatchNorm()
    optimizer_bn = torch.optim.Adam(model_bn.parameters(), lr=lr)
    
    losses_bn, grads_bn, learning_curve_bn, train_acc_bn, val_acc_bn = train(
        model_bn, optimizer_bn, criterion, train_loader, val_loader,
        epochs_n=epo, best_model_path='models/vgg_a_bn_best.pth', device=device
    )
    
    print("\n" + "="*50)
    print("Final Results:")
    print("="*50)
    print(f"VGG-A (without BN):")
    print(f"  - Best Validation Accuracy: {max(val_acc_no_bn):.4f}")
    print(f"  - Final Validation Accuracy: {val_acc_no_bn[-1]:.4f}")
    print(f"  - Final Training Loss: {learning_curve_no_bn[-1]:.4f}")
    print(f"\nVGG-A with BatchNorm:")
    print(f"  - Best Validation Accuracy: {max(val_acc_bn):.4f}")
    print(f"  - Final Validation Accuracy: {val_acc_bn[-1]:.4f}")
    print(f"  - Final Training Loss: {learning_curve_bn[-1]:.4f}")
    
    learning_rates = [1e-4, 5e-4, 1e-3, 2e-3]
    
    all_losses_no_bn = []
    all_losses_bn = []
    
    for lr_test in learning_rates:
        print(f"\nTesting with learning rate: {lr_test}")
    
        model_temp = VGG_A()
        optimizer_temp = torch.optim.Adam(model_temp.parameters(), lr=lr_test)
        losses, _, _, _, _ = train(
            model_temp, optimizer_temp, criterion, train_loader, val_loader,
            epochs_n=10, best_model_path=None, device=device
        )
        all_losses_no_bn.append(losses)
    
        model_bn_temp = VGG_A_BatchNorm()
        optimizer_bn_temp = torch.optim.Adam(model_bn_temp.parameters(), lr=lr_test)
        losses_bn, _, _, _, _ = train(
            model_bn_temp, optimizer_bn_temp, criterion, train_loader, val_loader,
            epochs_n=10, best_model_path=None, device=device
        )
        all_losses_bn.append(losses_bn)
    
    def flatten_losses(losses_list):
        flat = []
        for epoch_losses in losses_list:
            flat.extend(epoch_losses)
        return flat
    
    flat_losses_no_bn = [flatten_losses(losses) for losses in all_losses_no_bn]
    flat_losses_bn = [flatten_losses(losses) for losses in all_losses_bn]
    
    max_len = max(len(flat) for flat in flat_losses_no_bn + flat_losses_bn)
    
    def compute_envelope(flat_losses_list, max_len):
        min_curve = []
        max_curve = []
        for step in range(max_len):
            step_vals = []
            for flat in flat_losses_list:
                if step < len(flat):
                    step_vals.append(flat[step])
            if step_vals:
                min_curve.append(np.min(step_vals))
                max_curve.append(np.max(step_vals))
            else:
                min_curve.append(np.nan)
                max_curve.append(np.nan)
        return min_curve, max_curve
    
    min_no_bn, max_no_bn = compute_envelope(flat_losses_no_bn, max_len)
    min_bn, max_bn = compute_envelope(flat_losses_bn, max_len)
    
    plt.figure(figsize=(12, 6))
    plt.fill_between(range(len(min_no_bn)), min_no_bn, max_no_bn,
                     alpha=0.2, color='red', label='w/o BN Envelope')
    plt.fill_between(range(len(min_bn)), min_bn, max_bn,
                     alpha=0.2, color='blue', label='with BN Envelope')
    plt.plot(min_no_bn, 'r-', label='Min Loss (w/o BN)', linewidth=1, alpha=0.7)
    plt.plot(max_no_bn, 'r--', label='Max Loss (w/o BN)', linewidth=1, alpha=0.7)
    plt.plot(min_bn, 'b-', label='Min Loss (with BN)', linewidth=1, alpha=0.7)
    plt.plot(max_bn, 'b--', label='Max Loss (with BN)', linewidth=1, alpha=0.7)
    
    plt.xlabel('Training Step (Batch)')
    plt.ylabel('Loss')
    plt.title('Loss Landscape Per Step (Batch) – With vs Without BatchNorm')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/loss_landscape_per_step.png', dpi=150, bbox_inches='tight')
    plt.show()
        
    def compute_gradient_predictiveness(model, data_loader, criterion, device, num_steps=100):
        """
        gradient cosine similarity between consecutive steps
        """
        model.train()
        grad_predictiveness = []
        previous_grad = None
        
        for i, (x, y) in enumerate(data_loader):
            if i >= num_steps:
                break
                
            x, y = x.to(device), y.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            optimizer.zero_grad()
            
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            
            current_grad = []
            for param in model.parameters():
                if param.grad is not None:
                    current_grad.append(param.grad.view(-1))
            
            if current_grad:
                current_grad = torch.cat(current_grad)
                
                if previous_grad is not None:
                    cosine_sim = torch.dot(current_grad, previous_grad) / (torch.norm(current_grad) * torch.norm(previous_grad) + 1e-8)
                    grad_predictiveness.append(cosine_sim.item())
                
                previous_grad = current_grad
            else:
                grad_predictiveness.append(0)
            
            optimizer.step()
        
        return grad_predictiveness
    
    def compute_gradient_variance(model, data_loader, criterion, device, num_steps=100):
        """
        variance
        """
        model.train()
        gradient_variance = []
        gradients = []
        
        for i, (x, y) in enumerate(data_loader):
            if i >= num_steps:
                break
                
            x, y = x.to(device), y.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            optimizer.zero_grad()
            
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()

            grad_vector = []
            for param in model.parameters():
                if param.grad is not None:
                    grad_vector.append(param.grad.view(-1))
            
            if grad_vector:
                grad_vector = torch.cat(grad_vector)
                gradients.append(grad_vector)
            
            optimizer.step()

        if len(gradients) > 1:
            gradients = torch.stack(gradients)
            grad_mean = gradients.mean(dim=0)
            grad_var = ((gradients - grad_mean) ** 2).mean(dim=0)
            gradient_variance = grad_var.mean().item()
        
        return gradient_variance
    
    small_train_loader = get_cifar_loader(train=True, batch_size=32)
    
    print("\nAnalyzing VGG-A (without BN)...")
    model_no_bn = VGG_A()
    model_no_bn.load_state_dict(torch.load('models/vgg_a_best.pth'))
    model_no_bn.to(device)
    
    grad_predictiveness_no_bn = compute_gradient_predictiveness(model_no_bn, small_train_loader, criterion, device, num_steps=50)
    grad_variance_no_bn = compute_gradient_variance(model_no_bn, small_train_loader, criterion, device, num_steps=50)
    
    print("\nAnalyzing VGG-A (with BN)...")
    model_bn_loaded = VGG_A_BatchNorm()
    model_bn_loaded.load_state_dict(torch.load('models/vgg_a_bn_best.pth'))
    model_bn_loaded.to(device)
    
    grad_predictiveness_bn = compute_gradient_predictiveness(model_bn_loaded, small_train_loader, criterion, device, num_steps=50)
    grad_variance_bn = compute_gradient_variance(model_bn_loaded, small_train_loader, criterion, device, num_steps=50)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(grad_predictiveness_no_bn, label='w/o BN', color='red', linewidth=2, alpha=0.7)
    plt.plot(grad_predictiveness_bn, label='with BN', color='blue', linewidth=2, alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    plt.xlabel('Training Steps')
    plt.ylabel('Gradient Cosine Similarity')
    plt.title('Gradient Predictiveness (Cosine Similarity)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(grad_predictiveness_no_bn, bins=20, alpha=0.5, color='red', label='w/o BN', density=True)
    plt.hist(grad_predictiveness_bn, bins=20, alpha=0.5, color='blue', label='with BN', density=True)
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Density')
    plt.title('Gradient Predictiveness Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/gradient_predictiveness.png', dpi=150, bbox_inches='tight')
    #plt.show()
    
    print(f"\nGradient Predictiveness Results:")
    print(f"  - Without BN: Mean cosine similarity = {np.mean(grad_predictiveness_no_bn):.4f} ± {np.std(grad_predictiveness_no_bn):.4f}")
    print(f"  - With BN:    Mean cosine similarity = {np.mean(grad_predictiveness_bn):.4f} ± {np.std(grad_predictiveness_bn):.4f}")
    
    def compute_max_gradient_difference(model, data_loader, criterion, device, epsilon=0.01, num_steps=50):
        """
        Lipschitzness evaluation
        """
        model.train()
        gradient_differences = []
        
        initial_state = {name: param.clone() for name, param in model.named_parameters()}
        
        for i, (x, y) in enumerate(data_loader):
            if i >= num_steps:
                break
                
            x, y = x.to(device), y.to(device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            
            current_grad = []
            for param in model.parameters():
                if param.grad is not None:
                    current_grad.append(param.grad.view(-1))
            current_grad = torch.cat(current_grad) if current_grad else torch.tensor([])
            
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        param.add_(param.grad * epsilon / (torch.norm(param.grad) + 1e-8))
            
            optimizer.zero_grad()
            pred_new = model(x)
            loss_new = criterion(pred_new, y)
            loss_new.backward()
            
            new_grad = []
            for param in model.parameters():
                if param.grad is not None:
                    new_grad.append(param.grad.view(-1))
            new_grad = torch.cat(new_grad) if new_grad else torch.tensor([])
            
            if len(current_grad) > 0 and len(new_grad) > 0:
                grad_diff = torch.norm(new_grad - current_grad).item()
                gradient_differences.append(grad_diff)
            
            for name, param in model.named_parameters():
                param.data = initial_state[name].clone()
            
            optimizer.step()
        
        return gradient_differences
    
    print("\nComputing maximum gradient differences...")
    grad_diff_no_bn = compute_max_gradient_difference(model_no_bn, small_train_loader, criterion, device, epsilon=0.01, num_steps=50)
    grad_diff_bn = compute_max_gradient_difference(model_bn_loaded, small_train_loader, criterion, device, epsilon=0.01, num_steps=50)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(grad_diff_no_bn, label='w/o BN', color='red', linewidth=2, alpha=0.7)
    plt.plot(grad_diff_bn, label='with BN', color='blue', linewidth=2, alpha=0.7)
    plt.xlabel('Training Steps')
    plt.ylabel('Gradient Difference')
    plt.title('Maximum Difference in Gradient over Distance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(grad_diff_no_bn, bins=20, alpha=0.5, color='red', label='w/o BN', density=True)
    plt.hist(grad_diff_bn, bins=20, alpha=0.5, color='blue', label='with BN', density=True)
    plt.xlabel('Gradient Difference')
    plt.ylabel('Density')
    plt.title('Distribution of Gradient Differences')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/gradient_difference.png', dpi=150, bbox_inches='tight')
    #plt.show()
