import numpy as np
import librosa

def extract_log_cqt(
        waveform: np.ndarray,
        sr: int = 22050,
        hop_length: int = 512,
        fmin_note: str = "C2",
        n_octaves: int = 6,
        bins_per_semitone: int = 3) -> np.ndarray:
    
    bins_per_octave = 12 * bins_per_semitone
    n_bins = n_octaves * bins_per_octave
    cqt = librosa.cqt(y = waveform, sr = sr, hop_length = hop_length, fmin = librosa.note_to_hz(fmin_note), n_bins = n_bins, bins_per_octave= bins_per_octave)
    magnitude = np.abs(cqt)
    log_cqt = np.log1p(magnitude)
    return log_cqt.astype(np.float32)