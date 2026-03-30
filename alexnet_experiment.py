import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Set seed for reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")

# Check for latest precision supports
has_fp8 = hasattr(torch, 'float8_e4m3fn')
has_bf16 = torch.cuda.is_bf16_supported()
print(f"FP8 Support: {has_fp8}")
print(f"BF16 Support: {has_bf16}")

# Mini-AlexNet Architecture for CIFAR-10 (32x32)
class MiniAlexNet(nn.Module):
    def __init__(self, activation_name='relu', use_dropout=True):
        super(MiniAlexNet, self).__init__()
        
        # Select activation function
        if activation_name == 'relu':
            self.act = nn.ReLU(inplace=True)
        elif activation_name == 'sigmoid':
            self.act = nn.Sigmoid()
        elif activation_name == 'tanh':
            self.act = nn.Tanh()
        else:
            raise ValueError("Unknown activation")

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            self.act,
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            self.act,
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            self.act,
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            self.act,
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            self.act,
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        layers = [
            nn.Dropout() if use_dropout else nn.Identity(),
            nn.Linear(256 * 4 * 4, 4096),
            self.act,
            nn.Dropout() if use_dropout else nn.Identity(),
            nn.Linear(4096, 4096),
            self.act,
            nn.Linear(4096, 10),
        ]
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256 * 4 * 4)
        x = self.classifier(x)
        return x

def get_dataloaders(batch_size=128):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, precision):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Gradient tracking for "gradient propagation" analysis
    grad_norms = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Mixed Precision Handling
        dtype = torch.float32
        if precision == 'fp16':
            dtype = torch.float16
        elif precision == 'bf16':
            dtype = torch.bfloat16
        elif precision == 'fp8':
            # Note: Native FP8 in PyTorch 2.x often requires torch.cuda.amp.autocast with specific dtypes
            dtype = torch.float8_e4m3fn if hasattr(torch, 'float8_e4m3fn') else torch.float16

        with torch.cuda.amp.autocast(enabled=(precision != 'fp32'), dtype=dtype):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        if precision != 'fp32':
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Track gradient norms (e.g., first conv layer)
        if model.features[0].weight.grad is not None:
            grad_norms.append(model.features[0].weight.grad.norm().item())

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(dataloader)
    acc = 100. * correct / total
    avg_grad_norm = np.mean(grad_norms) if grad_norms else 0
    return avg_loss, acc, avg_grad_norm

def validate(model, dataloader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return running_loss / len(dataloader), 100. * correct / total

def run_experiment(activation, use_dropout, precision, epochs=5):
    print(f"\n--- Running: Activation={activation}, Dropout={use_dropout}, Precision={precision} ---")
    
    trainloader, testloader = get_dataloaders()
    model = MiniAlexNet(activation_name=activation, use_dropout=use_dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(precision != 'fp32'))
    
    history = []
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, train_acc, grad_norm = train_one_epoch(model, trainloader, criterion, optimizer, scaler, precision)
        val_loss, val_acc = validate(model, testloader, criterion)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Grad Norm: {grad_norm:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'grad_norm': grad_norm
        })
    
    total_time = time.time() - start_time
    return history, total_time, val_acc

def main():
    activations = ['relu', 'sigmoid', 'tanh']
    precisions = ['fp32', 'fp16', 'bf16']
    
    results = []
    
    # 1. Activation Comparison (Baseline FP16, Dropout True)
    for act in activations:
        hist, duration, final_acc = run_experiment(act, use_dropout=True, precision='fp16', epochs=5)
        results.append({
            'activation': act,
            'dropout': True,
            'precision': 'fp16',
            'val_acc': final_acc,
            'time': duration,
            'avg_grad_norm_last_epoch': hist[-1]['grad_norm'],
            'history': hist
        })

    # 2. Dropout vs No-Dropout (ReLU baseline)
    for dropout in [False]:
        hist, duration, final_acc = run_experiment('relu', use_dropout=dropout, precision='fp16', epochs=5)
        results.append({
            'activation': 'relu',
            'dropout': dropout,
            'precision': 'fp16',
            'val_acc': final_acc,
            'time': duration,
            'avg_grad_norm_last_epoch': hist[-1]['grad_norm'],
            'history': hist
        })

    # 3. Precision Comparison (ReLU, Dropout True)
    for prec in precisions:
        if prec == 'fp16': continue 
        try:
            hist, duration, final_acc = run_experiment('relu', use_dropout=True, precision=prec, epochs=5)
            results.append({
                'activation': 'relu',
                'dropout': True,
                'precision': prec,
                'val_acc': final_acc,
                'time': duration,
                'avg_grad_norm_last_epoch': hist[-1]['grad_norm'],
                'history': hist
            })
        except Exception as e:
            print(f"Skipping precision {prec} due to error: {e}")

    # Summary Output
    df = pd.DataFrame(results)
    print("\n" + "="*50)
    print("EXPERIMENT SUMMARY")
    print("="*50)
    summary_df = df.drop(columns=['history'])
    print(summary_df.to_string(index=False))
    
    df.to_csv('experiment_results.csv', index=False)
    
    # Save detailed history
    detailed_histories = []
    for r in results:
        for h in r['history']:
            h_copy = h.copy()
            h_copy.update({'activation': r['activation'], 'dropout': r['dropout'], 'precision': r['precision']})
            detailed_histories.append(h_copy)
    hist_df = pd.DataFrame(detailed_histories)
    hist_df.to_csv('detailed_epoch_history.csv', index=False)

    # --- PLOTTING FOR TERM PAPER ---
    print("\nGenerating plots for term paper...")
    
    # 1. Activation Comparison Plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    for act in activations:
        data = hist_df[(hist_df['activation'] == act) & (hist_df['dropout'] == True) & (hist_df['precision'] == 'fp16')]
        plt.plot(data['epoch'], data['val_acc'], marker='o', label=f'Activation: {act.upper()}')
    plt.title('Validation Accuracy by Activation Function')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for act in activations:
        data = hist_df[(hist_df['activation'] == act) & (hist_df['dropout'] == True) & (hist_df['precision'] == 'fp16')]
        plt.plot(data['epoch'], data['grad_norm'], marker='o', label=f'Activation: {act.upper()}')
    plt.title('Gradient Propagation (First Layer Norm)')
    plt.xlabel('Epoch')
    plt.ylabel('Grad Norm')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('activation_comparison.png')
    print("Saved 'activation_comparison.png'")

    # 2. Dropout Comparison Plot
    plt.figure(figsize=(6, 5))
    for dropout in [True, False]:
        label = 'With Dropout' if dropout else 'No Dropout'
        data = hist_df[(hist_df['activation'] == 'relu') & (hist_df['dropout'] == dropout) & (hist_df['precision'] == 'fp16')]
        plt.plot(data['epoch'], data['val_acc'], marker='o', label=label)
    plt.title('Impact of Dropout Regularization (ReLU)')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('dropout_comparison.png')
    print("Saved 'dropout_comparison.png'")
    
    # 3. Precision Comparison Plot
    plt.figure(figsize=(6, 5))
    for prec in hist_df['precision'].unique():
        data = hist_df[(hist_df['activation'] == 'relu') & (hist_df['dropout'] == True) & (hist_df['precision'] == prec)]
        plt.plot(data['epoch'], data['val_acc'], marker='o', label=f'Precision: {prec}')
    plt.title('GPU Innovation: Training Precision')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('precision_comparison.png')
    print("Saved 'precision_comparison.png'")

if __name__ == "__main__":
    main()
