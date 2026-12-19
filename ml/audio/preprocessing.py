from pathlib import Path
import numpy as np
import librosa

def load_audio(path: str | Path, sr: int = 22050, duration: float = 1.5, normalize: bool = True) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    target_len = int(sr * duration)
    
    if len(y) > target_len:
        y = y[:target_len]

    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))

    peak = np.max(np.abs(y))
    if normalize and peak > 1e-4:
        y = y / peak
    
    return y.astype(np.float32)