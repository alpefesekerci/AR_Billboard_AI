import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image

# 1. Ekran Kartını (GTX 1650 Ti) Devreye Sokuyoruz
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanilan İşlem Birimi: {device.type.upper()}")

# 2. Önceden Eğitilmiş Yapay Zeka Modelini (ResNet18) Yüklüyoruz
print("Yapay zeka modeli (ResNet18) yükleniyor...")
# weights=models.ResNet18_Weights.DEFAULT ile en güncel ve zeki halini indiriyoruz
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Amacımız sınıflandırma yapmak değil, görselin özelliklerini (imzasını) çıkarmak. 
# Bu yüzden modelin son katmanını siliyoruz.
model = torch.nn.Sequential(*list(model.children())[:-1])
model = model.to(device)
model.eval() # Modeli 'Eğitim' modundan 'Test/Kullanım' moduna alıyoruz

# 3. Fotoğrafları Yapay Zekanın Anlayacağı Formata (Tensör) Çeviren Filtreler
transform = transforms.Compose([
    transforms.Resize((224, 224)), # Boyutları eşitler
    transforms.ToTensor(),         # Matrise çevirir
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Renkleri optimize eder
])

# 4. Görselin İmzasını Çıkaran Ana Fonksiyon
def gorsel_imzasi_cikar(gorsel_yolu):
    try:
        # Fotoğrafı aç ve renkli formata (RGB) getir
        img = Image.open(gorsel_yolu).convert('RGB')
    except Exception as e:
        print(f"Hata: '{gorsel_yolu}' bulunamadi! Lütfen dosya adini kontrol et.")
        return None

    # Fotoğrafı filtrelerden geçirip ekran kartına (GPU) gönderiyoruz
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Yapay zekaya görseli verip 512 boyutlu sayısal imzasını alıyoruz
    with torch.no_grad():
        imza = model(img_tensor)
    
    return imza.flatten()

# --- ÇALIŞTIRMA VE TEST BÖLÜMÜ ---
print("-" * 30)
print("Görseller analiz ediliyor...")

imza_referans = gorsel_imzasi_cikar('referans.jpg')
imza_kamera = gorsel_imzasi_cikar('kamera.jpg')

if imza_referans is not None and imza_kamera is not None:
    # İki görselin imzası arasındaki matematiksel benzerliği (Kosinüs) ölçüyoruz
    benzerlik = F.cosine_similarity(imza_referans.unsqueeze(0), imza_kamera.unsqueeze(0))
    benzerlik_yuzdesi = benzerlik.item() * 100
    
    print(f"\nSonuç: İki görsel arasindaki benzerlik orani: % {benzerlik_yuzdesi:.2f}")
    
    # Basit bir karar mekanizması
    if benzerlik_yuzdesi > 75.0:
        print("✅ EŞLEŞME BAŞARILI! Bu pano veritabanimizdaki reklam ile ayni.")
    else:
        print("❌ EŞLEŞME BAŞARISIZ. Farkli görseller.")