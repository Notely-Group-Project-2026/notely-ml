"""Jedno źródło prawdy dla mapowania: nuta MIDI <-> indeks klasy (0..49)."""

import librosa

MIN_MIDI = 36  # C2
MAX_MIDI = 84  # C6
NUM_NOTES = MAX_MIDI - MIN_MIDI + 1  

# Dodatkowa klasa dla ciszy / braku aktywnego dźwięku fortepianu
SILENCE_CLASS = NUM_NOTES  
NUM_CLASSES = NUM_NOTES + 1 


def midi_to_class(midi_note: int | None) -> int:
    """Zamienia numer nuty MIDI (lub None dla ciszy) na indeks klasy 0..49."""
    if midi_note is None:
        return SILENCE_CLASS

    if not (MIN_MIDI <= midi_note <= MAX_MIDI):
        raise ValueError(
            f"Nuta MIDI {midi_note} poza obsługiwanym zakresem [{MIN_MIDI}, {MAX_MIDI}]"
        )

    return midi_note - MIN_MIDI


def class_to_label(class_idx: int) -> str:
    """Zamienia indeks klasy 0..49 na czytelną nazwę nuty (np. 'A4') lub 'SILENCE'."""
    if class_idx == SILENCE_CLASS:
        return "SILENCE"

    if not (0 <= class_idx < NUM_NOTES):
        raise ValueError(f"Indeks klasy {class_idx} poza zakresem [0, {NUM_CLASSES - 1}]")

    return librosa.midi_to_note(MIN_MIDI + class_idx)
