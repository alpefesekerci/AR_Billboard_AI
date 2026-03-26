import torch
import cv2

print("--- KURULUM TESTİ ---")
print("PyTorch Sürümü:", torch.__version__)
print("OpenCV Sürümü:", cv2.__version__)
print("-" * 20)
print("Ekran Kartı (CUDA) Aktif mi?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Kullanılan Ekran Kartı:", torch.cuda.get_device_name(0))
else:
    print("DİKKAT: Yapay zeka ekran kartını bulamadı, sadece işlemci (CPU) kullanılıyor.")