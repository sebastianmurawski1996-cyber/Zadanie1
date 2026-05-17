import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

# 1. Wczytanie obrazu zdalnego
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f6/Eiffel_tower_at_dawn_horizontal.jpg/960px-Eiffel_tower_at_dawn_horizontal.jpg"
print("Pobieranie zdjęcia")

# Symulacja przeglądarki
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
resp = urllib.request.urlopen(req)
img_arr = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img_bgr = cv2.imdecode(img_arr, -1)

# 2. Wyświetlenie oryginału (Matplotlib) 
# Zamieniamy BGR na RGB dla Matplotlib
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 6))
plt.imshow(img_rgb)
plt.title("1. ZDJĘCIE ORYGINALNE")
plt.show() 

# 3. Zmniejszenie o 50% i konwersja na Grayscale
wysokosc, szerokosc = img_bgr.shape[:2]
nowe_wymiary = (int(szerokosc * 0.5), int(wysokosc * 0.5))

# Skalowanie w dół
img_zmniejszony = cv2.resize(img_bgr, nowe_wymiary, interpolation=cv2.INTER_AREA)

# Konwersja do skali szarości (1 kanał)
img_szary = cv2.cvtColor(img_zmniejszony, cv2.COLOR_BGR2GRAY)

# 4. Obrót o 90 stopni
img_wynikowy = cv2.rotate(img_szary, cv2.ROTATE_90_CLOCKWISE)

# 5. Wyświetlenie obrazu po zmianach (Matplotlib)
plt.figure(figsize=(6, 10))
plt.imshow(img_wynikowy, cmap='gray')
plt.title("2. ZDJĘCIE WYNIKOWE (50% wielkości, Szary, Obrót 90°)")
plt.show()

# 6. Wyświetlenie macierzy obrazu
print("\nMACIERZ OBRAZU WYNIKOWEGO")
print(img_wynikowy)
print(f"\nRozmiar tablicy: {img_wynikowy.shape} (wysokość x szerokość w pikselach)")