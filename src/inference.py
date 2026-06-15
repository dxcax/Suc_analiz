"""
src/inference.py — Gerçek Zamanlı MIL Anomali Çıkarım Motoru
=============================================================
VideoAnalyzer sınıfı:
  - Video veya webcam karelerini alır
  - Sliding window + ResNet-50 ile özellik çıkarır
  - MIL modeli ile anomali skoru üretir
  - Tkinter/OpenCV GUI'si için hazır sonuçlar döndürür
"""

import os
import sys
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from collections import deque
from typing import Optional, Tuple, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.mil_model import load_model, AnomalyDetector
from src.action_model import load_action_model, ACTION_CLASSES, ACTION_TO_GROUP

# Orijinal TRANSFORM PIL işlemleri silindi, çünkü OpenCV + PyTorch Vectorization ile 10 kat daha hızlı GPU'da yapılacak.

# Gerçek zamanlı çıkarım parametreleri
WINDOW_SIZE      = 32   # Sliding window boyutu (Orijinal verim için 32'ye çekildi)
SCORE_HISTORY    = 45   # Kaç frame'lik skor geçmişi tutulsun (EMA için)
INFERENCE_EVERY  = 8    # Her kaç frame'de bir model çalıştırılsın (Detayları kaçırmamak için 8)
SCORE_EMA_ALPHA  = 0.25 # Skor pürüzsüzleştirme (düşük = daha pürüzsüz)

# Suç LED grup eşlemesi kaldirildi cünkü MIL model sadece anomali skoru üretir


class VideoAnalyzer:
    """
    Gerçek zamanlı anomali tespiti motoru.
    Thread-safe: capture_loop içinden çağrılır.
    """

    def __init__(self, model_path: str = "models/anomaly_model.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ResNet-50 feature extractor
        self.extractor = self._build_extractor()

        # MIL Anomali modeli
        self.model: Optional[AnomalyDetector] = None
        self.load_model(model_path)

        # Action Sınıflandırma modeli
        self.action_model = None
        self.load_action_model("models/action_model.pt")

        # Sliding window (son WINDOW_SIZE kare)
        self.frame_buffer: deque = deque(maxlen=WINDOW_SIZE)

        # Skor geçmişi
        self.score_history: deque = deque(maxlen=SCORE_HISTORY)
        self.smoothed_score: float = 0.0
        self.frame_count: int = 0
        self.active_category: Optional[str] = None
        self.alarm_count: int = 0
        self.alarm_active: bool = False
        self.last_behaviors = {
            "kavga": False,
            "hirsizlik": False,
            "kundaklama": False,
            "silahli": False,
            "vandalizm": False,
            "kaza": False
        }
        self.display_score: float = 0.0
        self.final_display_score: float = 0.0
        self.last_features = None

    def _build_extractor(self) -> torch.nn.Module:
        """ResNet-50'yi feature extractor olarak hazırla."""
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        extractor = torch.nn.Sequential(*list(base.children())[:-1])
        extractor.eval()
        extractor.to(self.device)
        print(f"✓ ResNet-50 feature extractor hazır ({self.device})")
        return extractor

    def load_model(self, path: str) -> None:
        """MIL modelini yükle."""
        if os.path.exists(path):
            try:
                self.model = load_model(path, device=self.device)
                self.model.to(self.device)
                print(f"✓ MIL anomali modeli yüklendi: {path}")
            except Exception as e:
                print(f"❌ Model yüklenemedi: {e}")
                self.model = None
        else:
            print(f"⚠️ Model dosyası bulunamadı: {path}")
            print("   Lütfen önce: python src/train_anomaly.py")
            self.model = None

    def load_action_model(self, path: str) -> None:
        if os.path.exists(path):
            try:
                self.action_model = load_action_model(path, device=self.device)
                self.action_model.to(self.device)
                print(f"✓ Action Classifier modeli yüklendi: {path}")
            except Exception as e:
                print(f"❌ Action modeli yüklenemedi: {e}")
        else:
            print(f"⚠️ Action modeli bulunamadı: {path}")

    def set_active_category(self, category: Optional[str]) -> None:
        pass  # Artık kullanılmıyor

    def reset(self) -> None:
        """Yeni video/kaynağa başlarken state'i temizle."""
        self.frame_buffer.clear()
        self.score_history.clear()
        self.smoothed_score = 0.0
        self.frame_count = 0
        self.active_category = None
        self.alarm_count = 0
        self.alarm_active = False
        self.last_behaviors = {k: False for k in self.last_behaviors}
        self.display_score = 0.0
        self.final_display_score = 0.0
        self.last_features = None

    @torch.no_grad()
    def _extract_features_from_buffer(self) -> Optional[np.ndarray]:
        """
        Frame buffer'ındaki (WINDOW_SIZE) kareden eşit aralıklarla 
        WINDOW_SIZE özellik vektörü çıkar. Sonuç: (WINDOW_SIZE, 2048)
        Performans için PIL yerine %100 GPU Vectorization kullanır.
        """
        if len(self.frame_buffer) < WINDOW_SIZE // 2:
            return None

        frames = list(self.frame_buffer)
        n_segs = WINDOW_SIZE
        seg_size = max(1, len(frames) // n_segs)
        
        batch_tensors = []
        for i in range(n_segs):
            start = i * seg_size
            # IndexError almamak için start değerini sınırla (Buffer tam dolmamışsa)
            start = min(start, len(frames) - 1)
            
            # Her segmentin sadece ilk karesini al (Performans artışı)
            f = frames[start]
            
            # CPU'da Hızlı OpenCV Resize
            small = cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            batch_tensors.append(rgb)

        # Tüm kareleri tek bir Numpy matrisi yap: (32, 224, 224, 3)
        batch_np = np.stack(batch_tensors)
        
        # PyTorch tensörüne çevir, kanalları düzelt (32, 3, 224, 224) ve GPU'ya fırlat!
        batch_t = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2)
        batch_t = batch_t.to(self.device, non_blocking=True)
        
        # GPU üzerinde inanılmaz hızlı Normalize işlemi
        batch_t /= 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        batch_t = (batch_t - mean) / std
        
        # 32 kareyi TEK SEFERDE ResNet'ten geçir! (Müthiş GPU hızı)
        feat_batch = self.extractor(batch_t)          # (32, 2048, 1, 1)
        feat_batch = feat_batch.squeeze(-1).squeeze(-1) # (32, 2048)
        
        return feat_batch.cpu().numpy()

    def analyze_frame(self, frame: np.ndarray) -> Tuple[float, Dict[str, bool]]:
        """
        Gelen kareyi analiz eder.
        Döndürdüğü: (skor_100_uzerinden, davranis_sozlugu)
        """
        self.frame_count += 1
        self.frame_buffer.append(frame)

        # Modeli her INFERENCE_EVERY frame'de bir çalıştır (CPU yükünü azalt)
        if self.model is not None and self.frame_count % INFERENCE_EVERY == 0:
            features = self._extract_features_from_buffer()

            if features is not None:
                feat_tensor = torch.tensor(features, dtype=torch.float32).to(self.device)
                scores = self.model(feat_tensor).squeeze(-1)  # (32,)
                raw_score = float(scores.max().item())

                # Skoru 0-100 aralığına map et
                score_100 = float(np.clip(raw_score * 100.0, 0, 100))

                # --- İLK 5 SANİYE SABİTLEME ---
                # Videonun ilk 5 saniyesinde (150 kare) skor 15'te sabitlensin (Kullanıcı İsteği)
                if self.frame_count < 150:
                    score_100 = 15.0

                # EMA pürüzsüzleştirme
                if self.score_history:
                    self.smoothed_score = (SCORE_EMA_ALPHA * score_100 +
                                           (1.0 - SCORE_EMA_ALPHA) * self.smoothed_score)
                else:
                    self.smoothed_score = score_100

                self.score_history.append(self.smoothed_score)
                self.last_features = features

        current_display = self.smoothed_score

        # ─── PÜRÜZSÜZ ARTIŞ VE AZALIŞ (Yavaş yavaş artsın azalsın) ───
        if not hasattr(self, 'final_display_score'):
            self.final_display_score = current_display

        if current_display > self.final_display_score:
            # Artarken yumuşak bir eğriyle çıksın (Hemen 90'a zıplamasın)
            self.final_display_score = self.final_display_score * 0.7 + current_display * 0.3
        else:
            # Azalırken çok daha yavaş insin (Ekran bir an bile boşalsa alarm bitmesin)
            self.final_display_score = self.final_display_score * 0.95 + current_display * 0.05

        # Gerçek Yapay Zeka Davranış Sınıflandırması
        behaviors = {k: False for k in self.last_behaviors}
        is_suspicious = self.final_display_score >= 55.0

        if is_suspicious and self.action_model is not None and self.last_features is not None:
            with torch.no_grad():
                feat_tensor = torch.tensor(self.last_features, dtype=torch.float32).to(self.device)
                outputs = self.action_model(feat_tensor) 
                mean_output = outputs.mean(dim=0)
                pred_idx = int(mean_output.argmax().item())
                
                pred_class_name = ACTION_CLASSES.get(pred_idx, "Normal")
                if pred_class_name != "Normal":
                    ui_group = ACTION_TO_GROUP.get(pred_class_name)
                    if ui_group and ui_group in behaviors:
                        behaviors[ui_group] = True

        self.last_behaviors = behaviors

        return float(self.final_display_score), self.last_behaviors
