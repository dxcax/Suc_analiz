import os

# =========================================================================
# KAGGLE KİMLİK BİLGİLERİ (API TOKEN)
# =========================================================================
# Veri setini indirebilmek için kendi Kaggle hesabınızın API anahtarı gereklidir.
# 1. https://www.kaggle.com/settings adresine gidin.
# 2. "Create New Token" butonuna tıklayarak kaggle.json dosyasını indirin.
# 3. İndirdiğiniz dosyanın içindeki username ve key değerlerini aşağıya yapıştırın.

os.environ["KAGGLE_USERNAME"] = "BURAYA_KAGGLE_KULLANICI_ADINIZI_YAZIN"
os.environ["KAGGLE_KEY"] = "BURAYA_KAGGLE_API_KEY_YAZIN"

def download_ucf_crime():
    # Kaggle API'sini import etmeden önce çevre değişkenlerinin (environment variables)
    # ayarlanmış olduğundan emin oluyoruz.
    import kaggle
    
    dataset_name = "mission-machine-learning/ucf-crime-dataset"
    download_path = "data/"
    
    print(f"{dataset_name} veri seti indiriliyor...")
    print("Boyut büyük olduğu için (yaklaşık 10-15 GB) internet hızınıza bağlı olarak bu işlem biraz sürebilir.")
    
    # Veri setini indir ve çıkart
    kaggle.api.dataset_download_files(dataset_name, path=download_path, unzip=True)
    
    print("İndirme ve çıkarma işlemi başarıyla tamamlandı!")
    print("Veri setiniz 'data/' klasörünün altında bulunmaktadır.")

if __name__ == "__main__":
    if os.environ["KAGGLE_USERNAME"] == "BURAYA_KAGGLE_KULLANICI_ADINIZI_YAZIN":
        print("HATA: Lütfen kodu çalıştırmadan önce KAGGLE_USERNAME ve KAGGLE_KEY değerlerini doldurun!")
    else:
        download_ucf_crime()
