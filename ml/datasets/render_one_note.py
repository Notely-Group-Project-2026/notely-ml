from pathlib import Path
import subprocess
import tempfile

import mido


def render_single_note_wav(
    midi_note: int,
    soundfont_path: str | Path,
    output_wav_path: str | Path,
    velocity: int = 80,
    duration_sec: float = 1.0,
    pre_delay_sec: float = 0.0,
    program: int = 0,
    sr: int = 22050,
) -> Path:
    """Renderuje pojedynczą nutę MIDI do pliku WAV przy użyciu FluidSynth.

    Args:
        midi_note: Wysokość nuty w standardzie MIDI (np. 60 = C4, 69 = A4).
        soundfont_path: Ścieżka do pliku SoundFont (.sf2 lub .sf3).
        output_wav_path: Ścieżka docelowa pliku .wav.
        velocity: Siła uderzenia klawisza (1-127).
        duration_sec: Czas trzymania klawisza w sekundach.
        pre_delay_sec: Opcjonalna cisza przed uderzeniem nuty (przyda się w augmentacji).
        program: Numer instrumentu General MIDI (0 = Acoustic Grand Piano, 1 = Bright Piano).
        sr: Docelowa częstotliwość próbkowania (Hz).
    """
    soundfont_path = Path(soundfont_path)
    output_wav_path = Path(output_wav_path)

    if not soundfont_path.exists():
        raise FileNotFoundError(f"Nie znaleziono SoundFontu: {soundfont_path}")

    # Upewniamy się, że katalog docelowy dla pliku WAV istnieje.
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Budujemy w pamięci prosty plik MIDI z jedną ścieżką (track).
    # Domyślne tempo MIDI to 120 BPM (2 uderzenia/s). Przy ticks_per_beat=480
    # jedna sekunda odpowiada dokładnie 960 tickom.
    ticks_per_beat = 480
    ticks_per_sec = ticks_per_beat * 2  # 960 ticków = 1.0 s przy 120 BPM

    midi_file = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi_file.tracks.append(track)

    pre_delay_ticks = int(round(pre_delay_sec * ticks_per_sec))
    duration_ticks = int(round(duration_sec * ticks_per_sec))

    # Wybór brzmienia fortepianu (program_change na kanale 0)
    track.append(mido.Message("program_change", program=program, time=0))
    # Wciśnięcie klawisza (note_on) po ewentualnym krótkim opóźnieniu
    track.append(
        mido.Message("note_on", note=midi_note, velocity=velocity, time=pre_delay_ticks)
    )
    # Puszczenie klawisza (note_off) po duration_sec sekundach
    track.append(
        mido.Message("note_off", note=midi_note, velocity=0, time=duration_ticks)
    )

    # 2. Zapisujemy MIDI do pliku tymczasowego i renderujemy go przez FluidSynth.
    # Plik tymczasowy usuwa się automatycznie po wyjściu z bloku `with`.
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=True) as tmp_midi:
        midi_file.save(tmp_midi.name)

        cmd = [
            "fluidsynth",
            "-ni",                  # -n: bez MIDI na żywo, -i: bez powłoki interaktywnej
            "-F", str(output_wav_path),  # zapis wyniku bezpośrednio do pliku WAV
            "-r", str(sr),          # częstotliwość próbkowania
            str(soundfont_path),
            tmp_midi.name,
        ]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return output_wav_path
