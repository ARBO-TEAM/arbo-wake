import argparse
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms frame expected by openWakeWord
DEFAULT_DURATION = 2.24  # 28 x 80 ms chunks

LABEL_INFO = {
    "pos": ("manual_pos", 'Ucapkan "hai arbo" dengan jelas'),
    "neg": ("manual_neg", "Ucapkan kata/kalimat lain (bukan 'hai arbo')"),
    "bg": ("manual_bg", "Diam / suara latar ruangan saja"),
}


def save_wav(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.astype(np.int16).tobytes())


def record_clip(num_samples: int, dev_idx: int) -> np.ndarray:
    import sounddevice as sd

    chunks: list[np.ndarray] = []
    remaining = num_samples
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        device=dev_idx,
    ) as stream:
        while remaining > 0:
            n = min(CHUNK_SAMPLES, remaining)
            audio, _ = stream.read(n)
            chunks.append(np.squeeze(audio).copy())
            remaining -= n
    return np.concatenate(chunks).astype(np.int16)


def analyze_clip(pcm: np.ndarray) -> tuple[float, float, str]:
    audio_f = pcm.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio_f))) if audio_f.size else 0.0
    rms = float(np.sqrt(np.mean(audio_f * audio_f))) if audio_f.size else 0.0
    if peak >= 0.99:
        warning = " [WARN: CLIPPED]"
    elif peak < 0.02:
        warning = " [WARN: TERLALU PELAN]"
    else:
        warning = ""
    return peak, rms, warning


def main() -> None:
    parser = argparse.ArgumentParser(description='Record labeled 16 kHz mono PCM16 clips for "hai arbo"')
    parser.add_argument("--label", choices=list(LABEL_INFO.keys()), default="pos", help="Clip label: pos, neg, or bg")
    parser.add_argument("--count", type=int, default=10, help="Number of clips to record")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="Clip duration in seconds")
    parser.add_argument("--device", type=int, default=None, help="Optional input microphone device index")
    parser.add_argument("--countdown", type=float, default=0.8, help="Countdown seconds before each clip starts")
    parser.add_argument("--no-enter", action="store_true", help="Auto-advance without waiting for Enter between clips")
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices and exit")
    parser.add_argument("--record-dir", type=str, default="recordings", help="Root folder for saved recordings")
    args = parser.parse_args()

    import sounddevice as sd

    if args.list_devices:
        print(sd.query_devices())
        return

    if args.count < 1:
        parser.error("--count must be >= 1")
    if args.duration <= 0:
        parser.error("--duration must be > 0")
    if args.countdown < 0:
        parser.error("--countdown must be >= 0")

    subdir, hint = LABEL_INFO[args.label]
    rec_root = Path(args.record_dir)
    if not rec_root.is_absolute():
        rec_root = BASE_DIR / rec_root
    out_dir = rec_root / subdir

    dev_idx = args.device if args.device is not None else sd.default.device[0]
    dev_name = sd.query_devices(dev_idx)["name"]
    num_samples = int(round(args.duration * SAMPLE_RATE))

    print(f"Mic aktif : [{dev_idx}] {dev_name}")
    print(f"Label     : {args.label} -> {out_dir}")
    print(f"Instruksi : {hint}")
    print(f"Target    : {args.count} klip x {args.duration:.2f}s ({num_samples} sampel @ {SAMPLE_RATE} Hz)")
    print("Tekan Ctrl+C untuk berhenti kapan saja.\n")

    saved = 0
    try:
        for i in range(1, args.count + 1):
            if not args.no_enter:
                try:
                    input(f"[{i}/{args.count}] Tekan Enter untuk mulai merekam...")
                except EOFError:
                    break

            if args.countdown > 0:
                print(f"[{i}/{args.count}] Bersiap ({args.countdown:.1f}s)...", end="", flush=True)
                time.sleep(args.countdown)
                print(" ", end="", flush=True)

            print(f"[{i}/{args.count}] MEREKAM ({args.duration:.2f}s)...", end="", flush=True)
            pcm = record_clip(num_samples, dev_idx)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = out_dir / f"{args.label}_{ts}_{i:02d}.wav"
            save_wav(out_path, pcm)
            saved += 1

            peak, rms, warning = analyze_clip(pcm)
            print(f" tersimpan {out_path.name} | peak={peak:.3f} rms={rms:.3f}{warning}")
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna.")

    print(f"\nSelesai. Total tersimpan: {saved} klip di {out_dir}")


if __name__ == "__main__":
    main()
