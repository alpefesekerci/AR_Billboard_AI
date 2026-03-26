from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# --- STABIL MODEL ---
# 'm' (Medium) modeli 'n' (Nano) modelinden cok daha zekidir. 
# Reklam panosu gibi nesneleri ayirt etmede cok daha basarilidir.
print("YOLOv8 Medium Modeli Yukleniyor...")
model = YOLO("yolov8m.pt") 

gorsel_yolu = "kamera.jpg"
print(f"'{gorsel_yolu}' analiz ediliyor...")

img = cv2.imread(gorsel_yolu)
if img is None:
    print(f"HATA: '{gorsel_yolu}' bulunamadi!")
    exit()
    
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Modeli calistiriyoruz. conf=0.20 ile hassasiyeti artirdik.
# Medium modeli billboardlari genelde 'refrigerator' (buzdolabi), 'tv' 
# veya 'sign' (tabela) gibi algilayabilir ama en buyuk kutu mantigimizla bunu asacagiz.
sonuclar = model(img_rgb, conf=0.20)
kutular = sonuclar[0].boxes

if len(kutular) == 0:
    print("Gorselde herhangi bir nesne tespit edilemedi.")
else:
    print(f"Gorselde {len(kutular)} adet nesne/alan bulundu.")
    
    # En buyuk alana sahip kutuyu bulalim
    en_buyuk_kutu = None
    en_buyuk_alan = 0
    
    for kutu in kutular:
        x1, y1, x2, y2 = map(int, kutu.xyxy[0])
        alan = (x2 - x1) * (y2 - y1)
        
        if alan > en_buyuk_alan:
            en_buyuk_alan = alan
            en_buyuk_kutu = (x1, y1, x2, y2)
    
    if en_buyuk_kutu:
        x1, y1, x2, y2 = en_buyuk_kutu
        kirpilmis_gorsel = img_rgb[y1:y2, x1:x2]

        kayit_adi = "kirpilmis_kamera.jpg"
        cv2.imwrite(kayit_adi, cv2.cvtColor(kirpilmis_gorsel, cv2.COLOR_RGB2BGR))
        print(f"Islem basariyla tamamlandi! Kirpilan gorsel kaydedildi.")

        plt.imshow(kirpilmis_gorsel)
        plt.title("YOLOv8 Medium Modeli Sonuclari")
        plt.axis('off')
        plt.show()