# regresi.py
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

# Data latihan
X = np.array([[50], [100], [150], [200]])
y = np.array([250, 500, 750, 1000])

# Latih model
model = LinearRegression()
model.fit(X, y)

# Mode interaktif matplotlib
plt.ion()
fig, ax = plt.subplots(figsize=(7,5))

history_luas = []
history_preds = []

while True:
    try:
        s = input("Masukkan luas rumah (m2) atau ketik -1 untuk berhenti: ")
        luas = float(s)
        if luas == -1:
            print("Program selesai.")
            break

        pred = model.predict([[luas]])[0]
        print(f"Harga rumah {luas} m2 diprediksi: {pred} juta")

        # Simpan history
        history_luas.append(luas)
        history_preds.append(pred)

        # Bersihkan axis
        ax.cla()

        # Gambar garis regresi lebih panjang (0..max)
        x_max = max(max(history_luas) if history_luas else 0, X.max()) * 1.2
        x_range = np.linspace(0, x_max, 200).reshape(-1,1)
        ax.plot(x_range.flatten(), model.predict(x_range), color="red", label="Garis regresi")

        # (opsional) Tampilkan data asli? hapus/comment jika tak mau titik biru
        ax.scatter(X.flatten(), y, color="blue", label="Data asli")

        # Tampilkan semua prediksi user
        if history_luas:
            ax.scatter(history_luas, history_preds, color="green", s=80, label="Prediksi input")

        # Garis bantu terakhir
        ax.axhline(y=pred, color="gray", linestyle="--")
        ax.axvline(x=luas, color="gray", linestyle="--")

        ax.set_xlabel("Luas Rumah (m2)")
        ax.set_ylabel("Harga (juta)")
        ax.legend()
        ax.set_title("Regresi Linear - Prediksi Harga Rumah")

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.1)

    except ValueError:
        print("Input tidak valid, masukkan angka.")

# Matikan interactive mode saat selesai
plt.ioff()
plt.show()
