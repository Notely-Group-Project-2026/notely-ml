"""Skrypt inferencji (predykcji) dla Etapu 1: rozpoznawanie pojedynczej nuty z pliku WAV.

Przykład użycia:
    python -m scripts.predict_note data/test_a4.wav
    python -m scripts.predict_note data/stage1/val/midi060_000.wav --top-k 5
"""

import argparse
from pathlib import Path

import torch

from ml.audio.features import extract_log_cqt
from ml.audio.preprocessing import load_audio
from ml.datasets.labels import class_to_label
from ml.models.note_cnn import PianoNoteCNN


def predict_note(
    wav_path: str | Path,
    checkpoint_path: str | Path = "checkpoints/stage1_best.pt",
    top_k: int = 3,
    normalize: bool = True,
) -> list[tuple[str, float]]:
    """Zwraca listę Top-K przewidywanych nut jako pary (nazwa_nuty, prawdopodobieństwo)."""
    wav_path = Path(wav_path)
    checkpoint_path = Path(checkpoint_path)

    if not wav_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {wav_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Nie znaleziono checkpointu modelu: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Przygotowanie wejścia dokładnie takim samym torem jak podczas treningu
    waveform = load_audio(wav_path, normalize=normalize)
    log_cqt = extract_log_cqt(waveform)

    # Kształt dla sieci Conv2d: (Batch=1, Kanały=1, F=216, T=65)
    x = torch.from_numpy(log_cqt).unsqueeze(0).unsqueeze(0).to(device)

    # 2. Załadowanie architektury oraz wytrenowanych wag
    model = PianoNoteCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Predykcja bez liczenia gradientów + zamiana logitów na prawdopodobieństwa (softmax)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=top_k)

    results: list[tuple[str, float]] = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        results.append((class_to_label(idx), prob))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rozpoznaje wysokość pojedynczej nuty fortepianowej z pliku WAV."
    )
    parser.add_argument("wav_path", type=Path, help="Ścieżka do pliku .wav")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/stage1_best.pt"),
        help="Ścieżka do wytrenowanych wag modelu (.pt)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Ile najbardziej prawdopodobnych nut wyświetlić (domyślnie 3)",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Wyłącza normalizację amplitudy (przydatne przy testowaniu plików z samą ciszą)",
    )
    args = parser.parse_args()

    predictions = predict_note(
        wav_path=args.wav_path,
        checkpoint_path=args.checkpoint,
        top_k=args.top_k,
        normalize=not args.no_normalize,
    )

    best_label, best_prob = predictions[0]
    print(f"Plik: {args.wav_path}")
    print(f"Rozpoznana nuta: {best_label} ({best_prob * 100:.1f}%)\n")
    print(f"Top-{len(predictions)} predykcji:")
    for rank, (label, prob) in enumerate(predictions, start=1):
        print(f"  {rank}. {label:<8} {prob * 100:5.2f}%")


if __name__ == "__main__":
    main()
