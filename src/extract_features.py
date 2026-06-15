"""
src/extract_features.py — ResNet-50 ile Video Özellik Çıkarımı
============================================================
Her video için:
  1. N=32 eşit temporal segment oluştur
  2. Her segmentten K=16 kare örnekle
  3. ResNet-50 avgpool katmanından 2048-d özellik çek
  4. Segment içindeki karelerin ortalamasını al
  5. Sonuç: (32, 2048) özellik matrisi → features/<kategori>/<video>.npy

Kullanım:
    python src/extract_features.py --input_dir data/videos --output_dir features
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from tqdm import tqdm

# Sabitler
NUM_SEGMENTS = 32   # Her videodan kaç temporal segment çıkarılacak
FRAMES_PER_SEG = 16 # Her segmentten kaç kare örneklenecek
IMG_SIZE = 224       # ResNet giriş boyutu

# Normal kategorilerinin listesi (etiket = 0)
NORMAL_CATEGORIES = {"normal", "normalvideos", "normal_videos"}

# ImageNet normalize transform
TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def build_feature_extractor(device: str = "cpu"):
    """ResNet-50 yükle, son FC katmanını kaldır (avgpool → 2048 özellik)."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    # Son FC katmanını kaldır
    extractor = torch.nn.Sequential(*list(model.children())[:-1])
    extractor.eval()
    extractor.to(device)
    print(f"✓ ResNet-50 feature extractor hazır ({device})")
    return extractor


@torch.no_grad()
def extract_video_features(
    video_path: str,
    extractor: torch.nn.Module,
    device: str = "cpu",
    num_segments: int = NUM_SEGMENTS,
    frames_per_seg: int = FRAMES_PER_SEG,
) -> np.ndarray:
    """
    Tek bir videodan (num_segments, 2048) özellik matrisi çıkar.
    Videodaki toplam kare sayısına bakılmaksızın eşit aralıklarla segment seçer.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_segments:
        cap.release()
        return None

    # Her segment için başlangıç karelerini hesapla
    seg_length = total_frames // num_segments
    segment_features = []

    for seg_idx in range(num_segments):
        seg_start = seg_idx * seg_length
        seg_end = min(seg_start + seg_length, total_frames)

        # Bu segment içinden frames_per_seg kadar kare seç
        frame_indices = np.linspace(seg_start, seg_end - 1, frames_per_seg, dtype=int)

        seg_frame_features = []
        for fi in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = TRANSFORM(frame_rgb).unsqueeze(0).to(device)
            feat = extractor(tensor)   # (1, 2048, 1, 1)
            feat = feat.squeeze().cpu().numpy()  # (2048,)
            seg_frame_features.append(feat)

        if seg_frame_features:
            seg_feat = np.mean(seg_frame_features, axis=0)  # (2048,)
        else:
            seg_feat = np.zeros(2048, dtype=np.float32)

        segment_features.append(seg_feat)

    cap.release()
    return np.array(segment_features, dtype=np.float32)  # (32, 2048)


def process_all_videos(input_dir: str, output_dir: str):
    """Tüm kategorilerdeki videoları işle ve özellikleri kaydet."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = build_feature_extractor(device)

    os.makedirs(output_dir, exist_ok=True)

    # Kategori klasörlerini tara
    categories = sorted([
        d for d in os.listdir(input_dir)
        if os.path.isdir(os.path.join(input_dir, d))
    ])

    print(f"\n{'=' * 60}")
    print(f"  Kategoriler: {', '.join(categories)}")
    print(f"  Çıktı: {output_dir}")
    print(f"  Cihaz: {device}")
    print(f"  Segment/video: {NUM_SEGMENTS}  |  Kare/segment: {FRAMES_PER_SEG}")
    print(f"{'=' * 60}\n")

    total_videos = 0
    success_videos = 0
    label_map = {}  # category_name → 0/1

    for cat in categories:
        cat_lower = cat.lower()
        label = 0 if cat_lower in NORMAL_CATEGORIES else 1
        label_map[cat] = label
        cat_path = os.path.join(input_dir, cat)
        out_cat = os.path.join(output_dir, cat)
        os.makedirs(out_cat, exist_ok=True)

        video_files = [
            f for f in sorted(os.listdir(cat_path))
            if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.wmv'))
        ]

        print(f"  [{label}] {cat}: {len(video_files)} video")
        for vf in tqdm(video_files, desc=f"    {cat}", leave=False):
            total_videos += 1
            video_path = os.path.join(cat_path, vf)
            out_path = os.path.join(out_cat, vf.rsplit('.', 1)[0] + '.npy')

            if os.path.exists(out_path):
                success_videos += 1
                continue  # Zaten işlenmiş, atla

            features = extract_video_features(video_path, extractor, device)
            if features is not None:
                np.save(out_path, features)
                success_videos += 1

    # Etiket haritasını kaydet
    label_map_path = os.path.join(output_dir, "label_map.npy")
    np.save(label_map_path, label_map)

    print(f"\n{'=' * 60}")
    print(f"  ✓ Tamamlandı!")
    print(f"  İşlenen: {success_videos}/{total_videos} video")
    print(f"  Etiketler: {label_map}")
    print(f"  Çıktı: {output_dir}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNet-50 Video Özellik Çıkarımı")
    parser.add_argument("--input_dir",  default="data/videos",  help="Ham video klasörü")
    parser.add_argument("--output_dir", default="features",      help="Özellik çıktı klasörü")
    args = parser.parse_args()

    process_all_videos(args.input_dir, args.output_dir)
