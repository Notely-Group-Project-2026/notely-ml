"""Generator zbioru pojedynczych nut fortepianowych + ciszy dla Etapu 1.

Podział Train / Val jest wykonany według barwy instrumentu (SoundFontu):
- Train: FluidR3_GM.sf2 oraz MuseScore_General_Lite.sf3
- Val:   TimGM6mb.sf2 (brzmienie niewidziane podczas treningu!)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import soundfile as sf

from ml.datasets.labels import MAX_MIDI, MIN_MIDI, SILENCE_CLASS, midi_to_class
from ml.datasets.render_one_note import render_single_note_wav

SR = 22050
CLIP_DURATION_SEC = 1.5
OUTPUT_DIR = Path("data/stage1")

TRAIN_SOUNDFONTS = [
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf3/MuseScore_General_Lite.sf3"),
]
VAL_SOUNDFONTS = [
    Path("/usr/share/sounds/sf2/TimGM6mb.sf2"),
]

TRAIN_SAMPLES_PER_SF_PER_NOTE = 5  # 2 soundfonty * 5 = 10 próbek na każdą nutę
VAL_SAMPLES_PER_SF_PER_NOTE = 3    # 1 soundfont * 3 = 3 próbki na każdą nutę
TRAIN_SILENCE_SAMPLES = 50
VAL_SILENCE_SAMPLES = 15


@dataclass(frozen=True)
class NoteRenderJob:
    """Opis pojedynczego pliku WAV do wyrenderowania (deterministyczny przed startem wątków)."""
    filepath: Path
    split: str
    midi_note: int
    class_idx: int
    soundfont_path: Path
    program: int
    velocity: int
    duration_sec: float
    pre_delay_sec: float


def build_note_jobs(rng: random.Random) -> list[NoteRenderJob]:
    """Przygotowuje kompletną listę zadań renderowania nut z zachowaniem deterministycznego losowania."""
    jobs: list[NoteRenderJob] = []

    for midi_note in range(MIN_MIDI, MAX_MIDI + 1):
        class_idx = midi_to_class(midi_note)

        # --- Zbiór treningowy (2 różne SoundFonty, 2 programy fortepianu: Grand i Bright) ---
        sample_idx = 0
        for sf_path in TRAIN_SOUNDFONTS:
            for _ in range(TRAIN_SAMPLES_PER_SF_PER_NOTE):
                filepath = OUTPUT_DIR / "train" / f"midi{midi_note:03d}_{sample_idx:03d}.wav"
                jobs.append(
                    NoteRenderJob(
                        filepath=filepath,
                        split="train",
                        midi_note=midi_note,
                        class_idx=class_idx,
                        soundfont_path=sf_path,
                        program=rng.choice([0, 1]),
                        velocity=rng.randint(45, 115),
                        duration_sec=rng.uniform(0.4, 1.2),
                        pre_delay_sec=rng.uniform(0.0, 0.25),
                    )
                )
                sample_idx += 1

        # --- Zbiór walidacyjny (osobny SoundFont niewidziany w treningu) ---
        sample_idx = 0
        for sf_path in VAL_SOUNDFONTS:
            for _ in range(VAL_SAMPLES_PER_SF_PER_NOTE):
                filepath = OUTPUT_DIR / "val" / f"midi{midi_note:03d}_{sample_idx:03d}.wav"
                jobs.append(
                    NoteRenderJob(
                        filepath=filepath,
                        split="val",
                        midi_note=midi_note,
                        class_idx=class_idx,
                        soundfont_path=sf_path,
                        program=0,
                        velocity=rng.randint(45, 115),
                        duration_sec=rng.uniform(0.4, 1.2),
                        pre_delay_sec=rng.uniform(0.0, 0.25),
                    )
                )
                sample_idx += 1

    return jobs


def run_render_job(job: NoteRenderJob) -> dict[str, str | int]:
    """Wykonuje jedno zadanie renderowania nuty i zwraca wiersz do metadata.csv."""
    render_single_note_wav(
        midi_note=job.midi_note,
        soundfont_path=job.soundfont_path,
        output_wav_path=job.filepath,
        velocity=job.velocity,
        duration_sec=job.duration_sec,
        pre_delay_sec=job.pre_delay_sec,
        program=job.program,
        sr=SR,
    )
    return {
        "filepath": job.filepath.as_posix(),
        "split": job.split,
        "midi_note": job.midi_note,
        "class_idx": job.class_idx,
        "soundfont": job.soundfont_path.name,
        "is_silence": 0,
    }


def generate_silence_samples(
    split: str,
    count: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> list[dict[str, str | int]]:
    """Generuje próbki ciszy oraz bardzo cichego szumu tła (klasa SILENCE)."""
    rows: list[dict[str, str | int]] = []
    out_dir = OUTPUT_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    num_samples = int(SR * CLIP_DURATION_SEC)

    for idx in range(count):
        filepath = out_dir / f"silence_{idx:03d}.wav"
        # Część próbek to niemal idealna cisza, część to delikatny szum pokoju/mikrofonu
        noise_amp = rng.uniform(0.0, 0.005)
        waveform = np_rng.normal(0.0, noise_amp, size=num_samples).astype(np.float32)
        sf.write(filepath, waveform, SR)

        rows.append(
            {
                "filepath": filepath.as_posix(),
                "split": split,
                "midi_note": "",
                "class_idx": SILENCE_CLASS,
                "soundfont": "silence",
                "is_silence": 1,
            }
        )

    return rows


def main() -> None:
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)

    # Szybkie sprawdzenie, czy wszystkie SoundFonty istnieją przed startem
    for sf_path in TRAIN_SOUNDFONTS + VAL_SOUNDFONTS:
        if not sf_path.exists():
            raise FileNotFoundError(f"Brak SoundFontu: {sf_path}")

    jobs = build_note_jobs(rng)
    print(f"Rozpoczynam renderowanie {len(jobs)} nut fortepianowych...")

    rows: list[dict[str, str | int]] = []
    # Równoległe uruchamianie FluidSynth (6 wątków) znacznie przyspiesza generowanie
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(run_render_job, job) for job in jobs]
        for done_count, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if done_count % 100 == 0 or done_count == len(jobs):
                print(f"  Postęp: {done_count}/{len(jobs)} nut")

    # Generowanie próbek ciszy dla obu zbiorów
    rows.extend(generate_silence_samples("train", TRAIN_SILENCE_SAMPLES, rng, np_rng))
    rows.extend(generate_silence_samples("val", VAL_SILENCE_SAMPLES, rng, np_rng))

    # Sortujemy wiersze po ścieżce, żeby metadata.csv było zawsze identyczne
    rows.sort(key=lambda r: str(r["filepath"]))

    metadata_path = OUTPUT_DIR / "metadata.csv"
    fieldnames = ["filepath", "split", "midi_note", "class_idx", "soundfont", "is_silence"]
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    train_count = sum(1 for r in rows if r["split"] == "train")
    val_count = sum(1 for r in rows if r["split"] == "val")
    print(f"\nGotowe! Zapisano {metadata_path}")
    print(f"  Train: {train_count} próbek")
    print(f"  Val:   {val_count} próbek")
    print(f"  Razem: {len(rows)} próbek")


if __name__ == "__main__":
    main()
