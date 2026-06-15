# 🕵️ Şüpheli Davranış Tespiti — MIL Anomali Analizi

Bu proje, güvenlik kameralarından (CCTV) ve video kaynaklarından **gerçek zamanlı olarak şüpheli davranışları (hırsızlık, kavga, silahlı saldırı, kundaklama vb.) tespit eden** gelişmiş bir Derin Öğrenme (Deep Learning) tabanlı masaüstü uygulamasıdır.

Uygulama, **UCF Crime** veri seti kullanılarak eğitilmiş özel bir **MIL (Multiple Instance Learning)** mimarisi ve **ResNet-50** özellik çıkarıcı altyapısı üzerine kurulmuştur. Modern ve şık bir kullanıcı arayüzüne sahiptir.

## ✨ Özellikler

- **Gerçek Zamanlı Anomali Tespiti:** Videolardaki suç unsurlarını anında algılar.
- **Yüksek Performanslı GPU Entegrasyonu:** İşlem yükü tamamen C++ (OpenCV) ve PyTorch vektörizasyon işlemleri ile GPU'ya optimize edilmiştir.
- **Yapay Zeka Veto Sistemi (Context Bias Önleyici):** Olayın bağlamını kavrayarak, karanlık ve boş sokaklardaki "yanlış alarmları" (False Positive) önler.
- **Yumuşak Geçiş ve Rampa Sistemi:** Skor geçişleri animasyonlu ve "Peak Hold & Decay" mantığı ile pürüzsüzdür. Ekrandaki ilk 5 saniyelik şok dalgasını engeller.
- **Gelişmiş Arayüz (HUD):** Canlı skor barı, geçmiş skor grafiği, anlık FPS ve davranış sınıflandırması (Kavga, Hırsızlık vs.) sunar.

## 🧠 Model Mimarisi

Sistem temelde 2 katmanlı bir yapay zeka hattına dayanır:
1. **ResNet-50 Feature Extractor:** Her kareden 2048 boyutunda anlamsal özellikler çıkartır.
2. **MIL (Multiple Instance Learning) Detector:** CVPR 2018 "Real-world Anomaly Detection in Surveillance Videos" mimarisi temel alınarak, normal videolar ile suç videoları arasındaki maksimum marjini bularak eğitilmiştir.
3. **Action Classifier (Davranış Sınıflandırıcı):** Tehlikenin türünü spesifik olarak 6 ana kategoriye ayırır (Kavga, Hırsızlık, Kundaklama vb.).

## 🚀 Kurulum

Sistemi lokalinizde çalıştırmak için Python 3.9+ gereklidir.

1. Depoyu klonlayın:
```bash
git clone https://github.com/KULLANICI_ADINIZ/supheli-davranis-tespiti.git
cd supheli-davranis-tespiti
```

2. Gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt
```

*(Not: Ekran kartınızı tam kapasite kullanmak için `torch` kütüphanesinin CUDA uyumlu versiyonunu yüklemeniz tavsiye edilir.)*

## 🎮 Kullanım

Uygulamayı başlatmak için ana dizinde şu komutu çalıştırın:
```bash
python app.py
```

- **Video Yükle:** Lokaldeki bir `.mp4` CCTV veya test videosunu analiz edebilirsiniz.
- **Webcam:** Anlık olarak kameranızdan analiz yapabilirsiniz.

## 📥 Veri Seti ve Test Videolarını İndirme

Projeyi test etmek veya sıfırdan eğitmek isterseniz **UCF Crime** veri setinin orijinal videolarına ihtiyacınız olacaktır. Projeye dahil ettiğimiz `download_dataset.py` betiği ile veri setini otomatik indirebilirsiniz.

1. [Kaggle](https://www.kaggle.com/) hesabınıza girin ve `Settings` sekmesinden **Create New Token** butonuna basarak `kaggle.json` dosyanızı indirin.
2. Proje ana dizinindeki `download_dataset.py` dosyasını bir metin editörü ile açın.
3. İçerisindeki boş olan `KAGGLE_USERNAME` ve `KAGGLE_KEY` kısımlarına kendi bilgilerinizi yapıştırın.
4. Betiği çalıştırın:
```bash
python download_dataset.py
```
Bu işlem veri setini otomatik olarak indirecek ve `data/` klasörünün içine çıkartacaktır. İndirme işlemi bittikten sonra bu klasördeki videoları programın "Video Yükle" butonundan seçerek test edebilirsiniz.

## 🛠️ Kendi Modelinizi Eğitme

Sistem halihazırda eğitilmiş ağırlıklarla (`models/` klasörü içinde) gelmektedir. Ancak kendi videolarınızla veya veri setini baştan eğitmek isterseniz eğitim betiklerini kullanabilirsiniz.

Eğitime başlamadan önce videoların özelliklerini (feature extraction) çıkarmanız gerekir:
```bash
python src/extract_features.py
```

Ardından MIL (Anomali) Modelini eğitmek için:
```bash
python src/train_anomaly.py
```

Davranış (Action Classifier) Modelini eğitmek için:
```bash
python src/train_action.py
```
Eğitim bittiğinde yeni ağırlık dosyaları otomatik olarak `models/` dizinine kaydedilecektir.

## 📂 Dizin Yapısı

- `app.py`: Ana Tkinter arayüz dosyası.
- `src/inference.py`: PyTorch model çıkarım ve optimizasyon motoru.
- `src/mil_model.py`: MIL anomali sinir ağının mimarisi ve eğitim kaybı (Hinge Loss) fonksiyonları.
- `src/action_model.py`: Davranışları sınıflandıran MLP ağı.
- `models/`: Eğitilmiş ağırlık dosyaları (`.pt`).
