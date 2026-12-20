from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from ml.audio.features import extract_log_cqt
from ml.audio.preprocessing import load_audio
from ml.datasets.render_one_note import render_single_note_wav


def main() -> None:
    soundfont = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
    wav_path = Path("data/test_a4.wav")
    plot_path = Path("data/test_a4_cqt.png")

    # 1. Wygeneruj dźwięk A4 (MIDI 69) przy użyciu prawdziwego SoundFontu
    render_single_note_wav(
        midi_note=84,
        soundfont_path=soundfont,
        output_wav_path=wav_path,
        velocity=90,
        duration_sec=1.0,
        program=0,
        sr=22050,
    )

    # 2. Wczytaj WAV naszym zunifikowanym pipeline'em (mono, 22050 Hz, 1.5 s)
    waveform = load_audio(wav_path, sr=22050, duration=1.5, normalize=True)

    # 3. Wyznacz macierz Log-CQT
    log_cqt = extract_log_cqt(waveform, sr=22050)

    peak_bin = int(np.argmax(log_cqt.mean(axis=1)))
    print(f"Wygenerowano: {wav_path}")
    print(f"Waveform: shape={waveform.shape}, dtype={waveform.dtype}, max={waveform.max():.3f}")
    print(f"Log-CQT:  shape={log_cqt.shape}, dtype={log_cqt.dtype}")
    print(f"Najmocniejsze pasmo częstotliwości dla A4: {peak_bin} (oczekiwane ~99)")

    # 4. Zapisz wizualizację spektrogramu prawdziwego pianina
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(log_cqt, origin="lower", aspect="auto", cmap="magma")
    ax.set_title("FluidR3 Grand Piano – A4 (MIDI 69) | Log-CQT")
    ax.set_xlabel("Ramka czasu (~23 ms / ramka)")
    ax.set_ylabel("Pasmo CQT (od C2, 3 pasma = 1 półton)")
    fig.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    print(f"Zapisano wykres: {plot_path}")


if __name__ == "__main__":
    main()
