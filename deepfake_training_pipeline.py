"""
Deepfake classification training script (PyTorch)
Expects dataset/clean and dataset/watermarked folders produced by the watermark pipeline.
"""

import argparse, os
from pathlib import Path
import torch, torch.nn as nn, torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

class WatermarkDataset(Dataset):
    def __init__(self, root_dir, split='train', val_ratio=0.2, seed=1234, transform=None):
        self.root = Path(root_dir)
        self.clean = list((self.root/'clean').glob('*.*'))
        self.fake = list((self.root/'watermarked').glob('*.*'))
        imgs = self.clean + self.fake
        labels = [0]*len(self.clean) + [1]*len(self.fake)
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
    for imgs, labels in tqdm(loader, desc='Train'):
        imgs=imgs.to(device); labels=labels.to(device)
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
        for imgs, labels in tqdm(loader, desc='Val'):
            imgs=imgs.to(device); labels=labels.to(device)
            outs = model(imgs)
            loss = criterion(outs, labels)
            losses.append(loss.item())
            _, p = torch.max(outs,1)
            preds.extend(p.cpu().numpy()); gts.extend(labels.cpu().numpy())
    return np.mean(losses), accuracy_score(gts,preds), precision_score(gts,preds), recall_score(gts,preds), f1_score(gts,preds)

def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device)
    train_tf = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                                   transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    val_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                   transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_ds = WatermarkDataset(args.data_root, split='train', transform=train_tf)
    val_ds = WatermarkDataset(args.data_root, split='val', transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    best_f1=0.0
    for epoch in range(args.epochs):
        print(f'---- Epoch {epoch+1}/{args.epochs} ----')
        tr_loss, tr_acc, tr_prec, tr_rec, tr_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device)
        print(f'Train Loss {tr_loss:.4f} Acc {tr_acc:.4f} F1 {tr_f1:.4f}')
        print(f'Val   Loss {val_loss:.4f} Acc {val_acc:.4f} F1 {val_f1:.4f}')
        scheduler.step(val_f1)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), args.save_model)
            print('Saved best model to', args.save_model)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--save_model', type=str, default='deepfake_detector_resnet18.pth')
    args = p.parse_args()
    run(args)
