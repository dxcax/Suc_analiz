"""
src/train_anomaly.py — MIL Anomali Dedektörü Eğitimi
=====================================================
Eğitim prosedürü:
  1. features/ klasöründen tüm .npy dosyalarını yükle
  2. Suç (label=1) ve Normal (label=0) videoları ayır
  3. Her epoch'ta rastgele suç/normal çiftleri seç
  4. MIL hinge loss ile eğit
  5. En iyi modeli kaydet → anomaly_model.pt

Kullanım:
    python src/train_anomaly.py --features_dir features --output models/anomaly_model.pt
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.mil_model import AnomalyDetector, mil_loss, save_model

# Eğitim Sabitleri
EPOCHS        = 100
BATCH_SIZE    = 32
LR            = 1e-3
WEIGHT_DECAY  = 5e-4
NUM_SEGMENTS  = 32
FEATURE_DIM   = 2048
NORMAL_CATEGORIES = {"normal", "normalvideos", "normal_videos"}


class VideoFeatureDataset(Dataset):
    """
    Eğitim için suç/normal video çiftleri döndüren Dataset.
    Her item: (crime_features, normal_features) — her biri (32, 2048)
    """

    def __init__(self, crime_files: list, normal_files: list):
        self.crime_files  = crime_files
        self.normal_files = normal_files
        self.length = max(len(crime_files), len(normal_files)) * 2

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        crime_path  = self.crime_files[idx % len(self.crime_files)]
        normal_path = self.normal_files[idx % len(self.normal_files)]
        crime_feat  = torch.tensor(np.load(crime_path),  dtype=torch.float32)
        normal_feat = torch.tensor(np.load(normal_path), dtype=torch.float32)
        return crime_feat, normal_feat


def load_feature_files(features_dir: str):
    """Tüm .npy özellik dosyalarını suç ve normal olarak ayır."""
    crime_files, normal_files = [], []
    label_map_path = os.path.join(features_dir, "label_map.npy")

    if os.path.exists(label_map_path):
        label_map = np.load(label_map_path, allow_pickle=True).item()
    else:
        label_map = {}

    for cat in os.listdir(features_dir):
        cat_path = os.path.join(features_dir, cat)
        if not os.path.isdir(cat_path):
            continue
        label = label_map.get(cat, 0 if cat.lower() in NORMAL_CATEGORIES else 1)
        for f in os.listdir(cat_path):
            if f.endswith(".npy"):
                full_path = os.path.join(cat_path, f)
                if label == 0:
                    normal_files.append(full_path)
                else:
                    crime_files.append(full_path)

    return crime_files, normal_files


def evaluate(model, crime_files, normal_files, device, n_samples=200):
    """AUC hesapla (segment başına max anomali skoru)."""
    model.eval()
    all_scores, all_labels = [], []
    sample_crime  = np.random.choice(crime_files,  min(n_samples // 2, len(crime_files)),  replace=False)
    sample_normal = np.random.choice(normal_files, min(n_samples // 2, len(normal_files)), replace=False)

    with torch.no_grad():
        for path in sample_crime:
            feat = torch.tensor(np.load(path), dtype=torch.float32).to(device)
            scores = model(feat).squeeze(-1)   # (32,)
            all_scores.append(scores.max().item())
            all_labels.append(1)

        for path in sample_normal:
            feat = torch.tensor(np.load(path), dtype=torch.float32).to(device)
            scores = model(feat).squeeze(-1)
            all_scores.append(scores.max().item())
            all_labels.append(0)

    auc = roc_auc_score(all_labels, all_scores)
    return auc


def train(features_dir: str, output_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nCihaz: {device}")

    crime_files, normal_files = load_feature_files(features_dir)
    print(f"Suç videosu:   {len(crime_files)}")
    print(f"Normal video:  {len(normal_files)}")

    if len(crime_files) == 0 or len(normal_files) == 0:
        print("❌ Yeterli veri yok! Önce extract_features.py çalıştırın.")
        return

    dataset = VideoFeatureDataset(crime_files, normal_files)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=0, pin_memory=False)

    model     = AnomalyDetector(input_dim=FEATURE_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    best_auc  = 0.0
    best_epoch = 0

    print(f"\n{'=' * 60}")
    print(f"  Eğitim Başlıyor — {EPOCHS} epoch, batch={BATCH_SIZE}")
    print(f"{'=' * 60}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for crime_feat, normal_feat in loader:
            crime_feat  = crime_feat.to(device)   # (B, 32, 2048)
            normal_feat = normal_feat.to(device)

            crime_scores  = model(crime_feat)   # (B, 32, 1)
            normal_scores = model(normal_feat)  # (B, 32, 1)

            loss = mil_loss(crime_scores, normal_scores)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        # Her 10 epoch'ta AUC hesapla
        if epoch % 10 == 0 or epoch == 1:
            auc = evaluate(model, crime_files, normal_files, device)
            flag = " ← En İyi!" if auc > best_auc else ""
            print(f"  Epoch {epoch:3d}/{EPOCHS}  |  Loss: {avg_loss:.4f}  |  AUC: {auc:.4f}{flag}")

            if auc > best_auc:
                best_auc   = auc
                best_epoch = epoch
                save_model(model, output_path, {
                    "epoch": epoch,
                    "auc":   auc,
                    "feature_dim": FEATURE_DIM,
                    "num_segments": NUM_SEGMENTS,
                })

    print(f"\n{'=' * 60}")
    print(f"  ✓ Eğitim Tamamlandı!")
    print(f"  En İyi AUC: {best_auc:.4f}  (Epoch {best_epoch})")
    print(f"  Model:      {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MIL Anomali Dedektörü Eğitimi")
    parser.add_argument("--features_dir", default="features",                   help="Özellik klasörü")
    parser.add_argument("--output",       default="models/anomaly_model.pt",    help="Model çıktı yolu")
    args = parser.parse_args()

    train(args.features_dir, args.output)
