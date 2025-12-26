"""
Optuna hyperparameter search for deepfake detector (ResNet18)

Usage:
    python train_optuna.py --data_root dataset --n_trials 30 --timeout 3600 --save_model best_optuna_model.pth

Notes:
- Auto-detects GPU (CUDA). For best performance run on machine with NVIDIA GPU + CUDA.
- Each trial trains for `epochs_per_trial` epochs (default 6). Increase for better evaluation but slower search.
- Saves study results (CSV) and best model.
"""

import argparse, os, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
import optuna
import matplotlib.pyplot as plt
import pandas as pd

class WatermarkDataset(Dataset):
    def __init__(self, root_dir, split='train', val_ratio=0.2, seed=1234, transform=None):
        self.root = Path(root_dir)
        self.clean = sorted(list((self.root/'clean').glob('*.*')))
        self.fake = sorted(list((self.root/'watermarked').glob('*.*')))
        imgs = self.clean + self.fake
        labels = [0]*len(self.clean) + [1]*len(self.fake)
        if len(imgs) == 0:
            raise RuntimeError('No images found in dataset. Make sure dataset/clean and dataset/watermarked exist.')
        np.random.seed(seed)
        idx = np.random.permutation(len(imgs))
        vsize = int(len(imgs)*val_ratio)
        if split=='train':
            sel = idx[vsize:]
        else:
            sel = idx[:vsize]
        self.samples = [imgs[i] for i in sel]
        self.labels = [labels[i] for i in sel]
        self.transform = transform

    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        p = self.samples[idx]; label = self.labels[idx]
        img = Image.open(p).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses=[]; preds=[]; gts=[]
    for imgs, labels in loader:
        imgs = imgs.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        outs = model(imgs)
        loss = criterion(outs, labels)
        loss.backward(); optimizer.step()
        losses.append(loss.item())
        _, p = torch.max(outs,1)
        preds.extend(p.cpu().numpy()); gts.extend(labels.cpu().numpy())
    return np.mean(losses), accuracy_score(gts,preds), precision_score(gts,preds), recall_score(gts,preds), f1_score(gts,preds)

def evaluate(model, loader, criterion, device):
    model.eval()
    losses=[]; preds=[]; gts=[]
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device); labels = labels.to(device)
            outs = model(imgs)
            loss = criterion(outs, labels)
            losses.append(loss.item())
            _, p = torch.max(outs,1)
            preds.extend(p.cpu().numpy()); gts.extend(labels.cpu().numpy())
    return np.mean(losses), accuracy_score(gts,preds), precision_score(gts,preds), recall_score(gts,preds), f1_score(gts,preds)

def objective(trial, args, device):
    # Hyperparameters to search
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-3)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 48, 64])
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'SGD'])
    weight_decay = trial.suggest_loguniform('weight_decay', 1e-6, 1e-3)
    dropout_p = trial.suggest_uniform('dropout', 0.0, 0.5)
    epochs = args.epochs_per_trial

    # Data transforms
    train_tf = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.1,0.1,0.1,0.01),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    val_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                 transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    train_ds = WatermarkDataset(args.data_root, split='train', transform=train_tf)
    val_ds = WatermarkDataset(args.data_root, split='val', transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    # Model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # replace fc with dropout + linear
    model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(model.fc.in_features, 2))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

    best_val_f1 = 0.0
    for epoch in range(epochs):
        tr_loss, tr_acc, tr_prec, tr_rec, tr_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device)
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        # Save best within trial to temp path
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
    return best_val_f1

def run_optuna(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device)
    storage = None
    study = optuna.create_study(direction='maximize', study_name=args.study_name)
    try:
        func = lambda t: objective(t, args, device)
        study.optimize(func, n_trials=args.n_trials, timeout=args.timeout, show_progress_bar=True)
    except KeyboardInterrupt:
        print('Interrupted, finishing.')

    print('Best trial:', study.best_trial.number, 'value:', study.best_value)
    print('Best params:', study.best_trial.params)
    # Save study results
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(study.trials_dataframe()).to_csv(out / 'optuna_trials.csv', index=False)
    with open(out / 'best_params.json', 'w') as f:
        json.dump(study.best_trial.params, f, indent=2)
    # Simple plot of trial values
    vals = [t.value for t in study.trials if t.value is not None]
    plt.figure(figsize=(8,4)); plt.plot(vals, marker='o'); plt.xlabel('trial'); plt.ylabel('val_f1'); plt.title('Optuna trial val_f1'); plt.grid(True); plt.savefig(out / 'optuna_values.png', bbox_inches='tight'); plt.close()
    print('Saved study outputs to', out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--n_trials', type=int, default=30)
    parser.add_argument('--timeout', type=int, default=None)
    parser.add_argument('--out_dir', default='optuna_results')
    parser.add_argument('--study_name', default='deepfake_optuna')
    parser.add_argument('--epochs_per_trial', type=int, default=6)
    args = parser.parse_args()
    run_optuna(args)
