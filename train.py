import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import numpy as np
import gc
from utils import Connect4VisionModel


# --- 2. DATASET ---
class Connect4Dataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.data = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_filename = str(self.data.iloc[idx, 0])
        img_path = os.path.join(self.img_dir, img_filename)
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        label = int(self.data.iloc[idx, 1])
        if self.transform: image = self.transform(image)
        return image, label


def get_loaders(csv_path, img_dir, batch_size=32, tactical_only=False):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    df = pd.read_csv(csv_path)
    if tactical_only:
        # UPDATED: Now looks for Horizontal (h_), Diagonal (d_), and Tactical (tactical_) tags
        filter_str = 'hard_|tactical_|h_game_|h_trap_|d_trap_'
        df = df[df['filename'].str.contains(filter_str, case=False, na=False)]
        print(f"Hardening Mode: Training on {len(df)} survival scenarios.")

    dataset = Connect4Dataset(df, img_dir, transform=transform)
    train_sz = int(0.9 * len(dataset))
    val_sz = len(dataset) - train_sz
    train_set, val_set = random_split(dataset, [train_sz, val_sz])
    return {
        'train': DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True),
        'val': DataLoader(val_set, batch_size=batch_size, shuffle=False)
    }


# --- 3. RUN EPOCH ---
def run_epoch(model, loader, criterion, optimizer, device, is_train=True):
    if is_train:
        model.train()
    else:
        model.eval()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="Training" if is_train else "Validating", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        if is_train: optimizer.zero_grad()
        with torch.set_grad_enabled(is_train):
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()
        running_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(acc=f"{100 * correct / total:.2f}%")
    return running_loss / len(loader), 100 * correct / total


# --- 4. MAIN ---
if __name__ == "__main__":
    CSV_FILE, IMG_DIR = "dataset/labels.csv", "dataset/images"
    HARD_MODEL, STRAT_MODEL = "models/best_connect4_model_hardened.pth", "models/best_connect4_model.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(CSV_FILE):
        loaders = get_loaders(CSV_FILE, IMG_DIR, tactical_only=True)
        model = Connect4VisionModel().to(device)

        # Load most recent progress
        if os.path.exists(HARD_MODEL):
            try:
                checkpoint = torch.load(HARD_MODEL, map_location=device, weights_only=False)
            except TypeError:
                checkpoint = torch.load(HARD_MODEL, map_location=device)

            model.load_state_dict(checkpoint)
            print("Resuming from hardened weights.")
        elif os.path.exists(STRAT_MODEL):
            try:
                checkpoint = torch.load(STRAT_MODEL, map_location=device, weights_only=False)
            except TypeError:
                checkpoint = torch.load(STRAT_MODEL, map_location=device)

            model.load_state_dict(checkpoint)

        optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        best_val_loss, patience, no_improvement = float('inf'), 3, 0

        for epoch in range(10):
            t_loss, t_acc = run_epoch(model, loaders['train'], criterion, optimizer, device, True)
            v_loss, v_acc = run_epoch(model, loaders['val'], criterion, optimizer, device, False)
            print(f"Epoch {epoch + 1} | Val Acc: {v_acc:.2f}% | Val Loss: {v_loss:.4f}")

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                torch.save(model.state_dict(), HARD_MODEL)
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= patience: break
    print("Hardening Complete.")