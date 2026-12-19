import torch
import csv
from pathlib import Path
import numpy as np
import random

from torch.utils.data import Dataset
from ml.audio.preprocessing import load_audio
from ml.audio.features import extract_log_cqt

class PianoNoteDataset(Dataset):
    def __init__(self, metadata_csv: str | Path, split: str, augment: bool = False):

        self.samples = []
        self.augment = augment

        with Path(metadata_csv).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.samples.append(row)


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, key):
        sample = self.samples[key]

        is_silence = int(sample["is_silence"]) == 1

        waveform = load_audio(sample["filepath"], normalize=not is_silence)

        if self.augment == True:
            if not is_silence:
                random_number = random.uniform(0.3,1.0)
                waveform = waveform * random_number
            noise_std = random.uniform(0.0, 0.01)
            noise = np.random.normal(0.0, noise_std, size= waveform.shape).astype(np.float32)
            waveform = waveform + noise

        log_cqt = extract_log_cqt(waveform=waveform) 
        x = torch.from_numpy(log_cqt).unsqueeze(0)
        y = torch.tensor(int(sample["class_idx"]), dtype=torch.long)
        return x,y

