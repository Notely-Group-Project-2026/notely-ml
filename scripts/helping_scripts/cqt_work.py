import numpy as np
import matplotlib.pyplot as plt
from ml.audio.features import extract_log_cqt

sr = 22050
duration = 1.0
f0 = 1046.5 # dzwiek

t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)

y_sin = np.sin(2 * np.pi * f0 * t)

envelope = np.exp(-3.0 * t)
y_piano = envelope * (
    np.sin(2 * np.pi * f0 * t)
    + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
    + 0.25 * np.sin(2 * np.pi * 3 * f0 * t)
    + 0.12 * np.sin(2 * np.pi * 4 * f0 * t)
)

cqt_sin = extract_log_cqt(y_sin, sr=sr)
cqt_piano = extract_log_cqt(y_piano, sr=sr)
print("Sinus CQT:", cqt_sin.shape, cqt_sin.dtype)
print("Piano CQT:", cqt_piano.shape, cqt_piano.dtype)

peak_bin = np.argmax(cqt_sin.mean(axis=1))
print("Najmocniejsze pasmo dla A4 (440 Hz):", peak_bin)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im0 = axes[0].imshow(cqt_sin, origin="lower", aspect="auto", cmap="magma")
axes[0].set_title("Czysta sinusoida A4 (440 Hz)")
axes[0].set_xlabel("Ramka czasu")
axes[0].set_ylabel("Pasmo CQT (3 pasma = 1 półton)")
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(cqt_piano, origin="lower", aspect="auto", cmap="magma")
axes[1].set_title("Syntetyczne pianino A4 (4 harmoniczne + wygaszanie)")
axes[1].set_xlabel("Ramka czasu")
axes[1].set_ylabel("Pasmo CQT")
fig.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show("data/cqt_demo.png")
