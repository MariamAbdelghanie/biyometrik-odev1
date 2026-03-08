import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# Veri Dosyasının Okunması
# -----------------------------------------------------------
# Features.npz dosyası, biyometrik sistem tarafından çıkarılan
# özellik vektörlerini içermektedir.
# Veri boyutu: (10, 110, 6)
# 10 farklı zaman, 110 kişi ve her kişi için 6 boyutlu özellik vektörü

data = np.load("Features.npz")
Features = data["Features"]

print("Orijinal veri boyutu:", Features.shape)

# -----------------------------------------------------------
# İlk 100 Kişinin Seçilmesi
# -----------------------------------------------------------
# Ödev yönergesine göre son 10 kişiye ait veriler dikkate
# alınmayacaktır. Bu nedenle yalnızca ilk 100 kişinin
# biyometrik verileri kullanılacaktır.

Features = Features[:, :100, :]

print("Kullanılan veri boyutu:", Features.shape)

# -----------------------------------------------------------
# Özellik Vektörlerinin Normalizasyonu
# -----------------------------------------------------------
# Tüm özellik değerlerinin [0,1] aralığında olması için
# min-max normalizasyon yöntemi uygulanmaktadır.

min_val = Features.min()
max_val = Features.max()

Features = (Features - min_val) / (max_val - min_val)

# -----------------------------------------------------------
# Genuine Score Hesaplama
# -----------------------------------------------------------
# Genuine skorları, aynı kişiye ait fakat farklı zamanlarda
# elde edilen özellik vektörlerinin karşılaştırılması ile
# hesaplanmaktadır.

genuine_scores = []

for person in range(100):

    for i in range(10):

        for j in range(i + 1, 10):

            x = Features[i, person]
            y = Features[j, person]

            # Öklid mesafesinin hesaplanması
            distance = np.linalg.norm(x - y)

            # Skor hesaplama
            score = 1 / (1 + distance)

            genuine_scores.append(score)

# -----------------------------------------------------------
# Imposter Score Hesaplama
# -----------------------------------------------------------
# Imposter skorları, farklı kişilere ait özellik vektörlerinin
# karşılaştırılması ile elde edilmektedir.

imposter_scores = []

for t in range(10):

    for p1 in range(100):

        for p2 in range(p1 + 1, 100):

            x = Features[t, p1]
            y = Features[t, p2]

            distance = np.linalg.norm(x - y)

            score = 1 / (1 + distance)

            imposter_scores.append(score)

# Liste yapılarını numpy dizisine dönüştürme
genuine_scores = np.array(genuine_scores)
imposter_scores = np.array(imposter_scores)

print("Genuine skor sayısı:", len(genuine_scores))
print("Imposter skor sayısı:", len(imposter_scores))

# -----------------------------------------------------------
# Genuine ve Imposter Skor Dağılımlarının Çizdirilmesi
# -----------------------------------------------------------
# Bu grafik, aynı kişiye ait skorlar ile farklı kişilere ait
# skorların dağılımını göstermektedir.

plt.figure(figsize=(8,6))

plt.hist(genuine_scores, bins=50, alpha=0.6, label="Genuine Scores", density=True)
plt.hist(imposter_scores, bins=50, alpha=0.6, label="Imposter Scores", density=True)

plt.xlabel("Score")
plt.ylabel("Olasılık Yoğunluğu")
plt.title("Genuine ve Imposter Score Dağılımı")
plt.legend()
plt.grid(True)

plt.savefig("score_distribution.png", dpi=300)
plt.show()

# -----------------------------------------------------------
# FAR ve FRR Hesaplama
# -----------------------------------------------------------
# Eşik değerlerine göre yanlış kabul oranı (FAR) ve
# yanlış ret oranı (FRR) hesaplanmaktadır.

thresholds = np.linspace(0, 1, 200)

FAR = []
FRR = []

for t in thresholds:

    far = np.sum(imposter_scores >= t) / len(imposter_scores)

    frr = np.sum(genuine_scores < t) / len(genuine_scores)

    FAR.append(far)
    FRR.append(frr)

FAR = np.array(FAR)
FRR = np.array(FRR)

# -----------------------------------------------------------
# EER (Equal Error Rate) Hesaplama
# -----------------------------------------------------------
# FAR ve FRR değerlerinin eşitlendiği noktaya karşılık gelen
# hata oranı EER olarak adlandırılmaktadır.

difference = np.abs(FAR - FRR)

index = np.argmin(difference)

EER = (FAR[index] + FRR[index]) / 2

print("EER değeri:", EER)

# -----------------------------------------------------------
# FAR ve FRR Eğrilerinin Çizdirilmesi
# -----------------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(thresholds, FAR, label="FAR")
plt.plot(thresholds, FRR, label="FRR")

plt.scatter(thresholds[index], EER, label="EER Noktası")

plt.xlabel("Threshold")
plt.ylabel("Hata Oranı")
plt.title("FAR ve FRR Değişimi")
plt.legend()
plt.grid(True)

plt.savefig("far_frr_curve.png", dpi=300)
plt.show()

# -----------------------------------------------------------
# FAR - FRR Eğrisi (ROC Benzeri Grafik)
# -----------------------------------------------------------
# FAR değerlerine karşılık gelen FRR değerleri çizdirilerek
# sistem performansı görsel olarak analiz edilmektedir.

plt.figure(figsize=(8,6))

plt.plot(FAR, FRR)

plt.xlabel("False Acceptance Rate (FAR)")
plt.ylabel("False Reject Rate (FRR)")
plt.title("FAR - FRR Eğrisi")
plt.grid(True)

plt.savefig("far_vs_frr_curve.png", dpi=300)
plt.show()