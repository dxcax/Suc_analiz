import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.action_model import ActionClassifier, ACTION_CLASSES

EPOCHS = 60
BATCH_SIZE = 128
LR = 1e-3

# İsimden ID'ye ters eşleme
CLASS_TO_ID = {v.lower(): k for k, v in ACTION_CLASSES.items()}

class ActionFeatureDataset(Dataset):
    """
    Tüm .npy özellik dosyalarını yükler.
    Her segment (2048-dim) ayrı bir veri noktası olarak kabul edilir.
    """
    def __init__(self, features_dir: str):
        self.features = []
        self.labels = []
        
        print("Özellikler yükleniyor...")
        for cat in os.listdir(features_dir):
            cat_path = os.path.join(features_dir, cat)
            if not os.path.isdir(cat_path):
                continue
                
            cat_lower = cat.lower()
            label_id = CLASS_TO_ID.get(cat_lower)
            if label_id is None:
                continue # Bilinmeyen kategori
                
            for f in os.listdir(cat_path):
                if f.endswith(".npy"):
                    feat_array = np.load(os.path.join(cat_path, f)) # (32, 2048)
                    for i in range(feat_array.shape[0]):
                        self.features.append(feat_array[i])
                        self.labels.append(label_id)
                        
        self.features = np.array(self.features, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        print(f"Toplam segment sayısı: {len(self.labels)}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx]), torch.tensor(self.labels[idx])

def train(features_dir: str, output_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}")

    dataset = ActionFeatureDataset(features_dir)
    if len(dataset) == 0:
        print("❌ Eğitim için özellik bulunamadı.")
        return

    # Veri setini %80 train, %20 test olarak ayır (basit ayrım)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ActionClassifier(input_dim=2048, num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    best_acc = 0.0

    print(f"\nEğitim Başlıyor — {EPOCHS} epoch")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(feats) # (B, 8)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        # Test (Doğrulama)
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for feats, labels in test_loader:
                feats, labels = feats.to(device), labels.to(device)
                outputs = model(feats)
                preds = outputs.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        acc = accuracy_score(all_labels, all_preds)
        scheduler.step(acc)
        
        flag = " ← En İyi!" if acc > best_acc else ""
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Accuracy: %{acc*100:.2f}{flag}")
            
        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model_state": model.state_dict(),
                "input_dim": 2048,
                "acc": acc,
                "epoch": epoch
            }, output_path)

    print(f"\n✓ Eğitim Tamamlandı! En İyi Accuracy: %{best_acc*100:.2f}")
    print(f"Model kaydedildi: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", default="features")
    parser.add_argument("--output", default="models/action_model.pt")
    args = parser.parse_args()
    train(args.features_dir, args.output)
