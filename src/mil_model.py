"""
src/mil_model.py — Multiple Instance Learning (MIL) Anomali Tespit Modeli
CVPR 2018: "Real-world Anomaly Detection in Surveillance Videos" (Sultani et al.)

Mimari:
  - 3 katmanlı MLP + Dropout
  - Giriş: ResNet-50 avgpool özellikleri (2048 boyut)
  - Çıkış: Anomali skoru [0, 1]
  - Kayıp: MIL Hinge Loss (normal videolardan suç videolarını max-margin ile ayır)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnomalyDetector(nn.Module):
    """
    MIL anomali dedektörü.
    Her video segmentine bir anomali skoru atar.
    """

    def __init__(self, input_dim: int = 2048, dropout: float = 0.6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_segments, feature_dim) veya (batch, feature_dim)
        Returns:
            scores: (batch, num_segments, 1) veya (batch, 1)
        """
        return self.net(x)


def mil_loss(
    scores_crime: torch.Tensor,   # (batch, num_segments, 1) — suç videoları
    scores_normal: torch.Tensor,  # (batch, num_segments, 1) — normal videolar
    l1_lambda: float = 8e-5,
    smooth_lambda: float = 8e-5,
) -> torch.Tensor:
    """
    MIL Hinge Loss + Düzgünleştirme Kaybı (smoothness & sparsity).

    Hedef:
      - Suç videosundaki en yüksek anomali segmenti ≥ Normal videodaki en yüksek segment + margin
      - Segmentler arası anomali skorları ani değişmesin (pürüzsüzlük)
      - Suç videolarında mümkün az segment şüpheli sayılsın (seyreklik)
    """
    # Her videodaki en yüksek anomali segmentini seç (MIL: en kötü durum)
    scores_crime = scores_crime.squeeze(-1)    # (batch, num_segments)
    scores_normal = scores_normal.squeeze(-1)  # (batch, num_segments)

    max_crime = scores_crime.max(dim=1)[0]   # (batch,)
    max_normal = scores_normal.max(dim=1)[0] # (batch,)

    # 1. Hinge loss: max(0, 1 - max_crime + max_normal)
    hinge = torch.clamp(1.0 - max_crime + max_normal, min=0.0).mean()

    # 2. L1 düzgünleştirme (temporal smoothness): Ardışık segmentler arası fark
    smooth = torch.mean(torch.abs(scores_crime[:, 1:] - scores_crime[:, :-1]))

    # 3. Seyreklik kaybı (L1 sparsity): suç videolarında az segment ateşlensin
    sparse = torch.mean(scores_crime)

    total = hinge + smooth_lambda * smooth + l1_lambda * sparse
    return total


def save_model(model: AnomalyDetector, path: str, metadata: dict = None):
    """Modeli ve metadata'yı kaydet."""
    checkpoint = {
        "model_state": model.state_dict(),
        "input_dim": model.net[0].in_features,
        "metadata": metadata or {},
    }
    torch.save(checkpoint, path)
    print(f"✓ Model kaydedildi: {path}")


def load_model(path: str, device: str = "cpu") -> AnomalyDetector:
    """Kaydedilmiş modeli yükle."""
    checkpoint = torch.load(path, map_location=device)
    input_dim = checkpoint.get("input_dim", 2048)
    model = AnomalyDetector(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model
