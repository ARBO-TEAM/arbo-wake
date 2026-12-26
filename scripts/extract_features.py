import argparse
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from openwakeword.utils import AudioFeatures
from scipy import signal

DEFAULT_WAV_ROOT = Path(r"E:\test\openwakeup-upgrade\data\hai_arbo")
DEFAULT_RIR_DIR = Path(r"E:\test\openwakeup\data\mit_rirs")
DEFAULT_BG_DIR = Path(r"E:\test\openwakeup\data\background_clips")

SR = 16000
EXPECTED_SHAPE_TAIL = (16, 96)

SPLITS = [
    ("positive_train", "positive_features_train.npy"),
    ("positive_test", "positive_features_test.npy"),
    ("negative_train", "negative_features_train.npy"),
    ("negative_test", "negative_features_test.npy"),
]


def load_wav_mono_16k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != SR:
        new_len = max(1, int(round(len(y) * SR / sr)))
        y = signal.resample(y, new_len).astype(np.float32)
    return np.asarray(y, dtype=np.float32)


def load_audio_bank(directory: Path, label: str) -> list[np.ndarray]:
    if not directory.is_dir():
        print(f"[WARN] {label} dir not found: {directory} (skipping {label} mixing)", flush=True)
        return []
    clips: list[np.ndarray] = []
    for p in sorted(directory.glob("*.wav")):
        try:
            y = load_wav_mono_16k(p)
            if y.size > 0 and np.isfinite(y).all():
                clips.append(y)
        except Exception as exc:
            print(f"[WARN] Failed loading {label} clip {p.name}: {exc}", flush=True)
    print(f"[LOAD] {label}: {len(clips)} wav clips from {directory}", flush=True)
    return clips


def place_right_aligned(y: np.ndarray, clip_len: int, py_rng: random.Random) -> tuple[np.ndarray, int, int]:
    """Place waveform into clip_len buffer so wake phrase ends inside the last ~750ms."""
    buf = np.zeros(clip_len, dtype=np.float32)
    if len(y) >= clip_len:
        # Keep the tail where the wake phrase completes.
        buf[:] = y[-clip_len:]
        return buf, 0, clip_len

    slack = clip_len - len(y)
    # Jitter end position by 0..450ms (clamped by available slack) so completion stays in last ~750ms.
    max_tail_pad = min(slack, int(0.45 * SR))
    tail_pad = py_rng.randint(0, max_tail_pad) if max_tail_pad > 0 else 0
    end = clip_len - tail_pad
    start = end - len(y)
    buf[start:end] = y
    return buf, start, end


def apply_rir(buf: np.ndarray, rir: np.ndarray, py_rng: random.Random) -> np.ndarray:
    dry_peak = float(np.max(np.abs(buf)))
    if dry_peak < 1e-6:
        return buf
    ir = rir.astype(np.float32, copy=False)
    ir_energy = float(np.sqrt(np.sum(ir * ir) + 1e-9))
    ir_norm = ir / ir_energy
    conv = signal.fftconvolve(buf, ir_norm, mode="full")[: len(buf)].astype(np.float32)
    wet_peak = float(np.max(np.abs(conv)))
    if wet_peak < 1e-6:
        return buf
    conv = conv * (dry_peak / wet_peak)
    wet = py_rng.uniform(0.35, 0.85)
    mixed = (1.0 - wet) * buf + wet * conv
    mixed_peak = float(np.max(np.abs(mixed)))
    if mixed_peak > 1e-6:
        mixed = mixed * (dry_peak / mixed_peak)
    return mixed


def sample_bg_segment(bg: np.ndarray, clip_len: int, py_rng: random.Random) -> np.ndarray:
    if len(bg) >= clip_len:
        start = py_rng.randint(0, len(bg) - clip_len)
        return bg[start : start + clip_len].astype(np.float32, copy=False)
    repeats = (clip_len + len(bg) - 1) // len(bg)
    return np.tile(bg, repeats)[:clip_len].astype(np.float32, copy=False)


def mix_background(
    buf: np.ndarray,
    speech_start: int,
    speech_end: int,
    bg: np.ndarray,
    py_rng: random.Random,
) -> np.ndarray:
    region = buf[speech_start:speech_end] if speech_end > speech_start else buf
    speech_rms = float(np.sqrt(np.mean(region * region) + 1e-9))
    if speech_rms < 1e-6:
        return buf
    seg = sample_bg_segment(bg, len(buf), py_rng)
    bg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-9))
    if bg_rms < 1e-6:
        return buf
    snr_db = py_rng.uniform(5.0, 25.0)
    target_bg_rms = speech_rms * (10.0 ** (-snr_db / 20.0))
    return buf + seg * (target_bg_rms / bg_rms)


def prepare_split_audio(
    split_dir: Path,
    clip_len: int,
    rirs: list[np.ndarray],
    bgs: list[np.ndarray],
    use_bg_rir: bool,
    py_rng: random.Random,
) -> np.ndarray:
    wav_paths = sorted(split_dir.glob("*.wav"))
    if not wav_paths:
        raise FileNotFoundError(f"No WAV files found in {split_dir}")

    clips = np.empty((len(wav_paths), clip_len), dtype=np.int16)
    for i, p in enumerate(wav_paths):
        y = load_wav_mono_16k(p)
        buf, start, end = place_right_aligned(y, clip_len, py_rng)
        if use_bg_rir:
            if rirs and py_rng.random() < 0.50:
                buf = apply_rir(buf, rirs[py_rng.randrange(len(rirs))], py_rng)
            if bgs and py_rng.random() < 0.65:
                buf = mix_background(buf, start, end, bgs[py_rng.randrange(len(bgs))], py_rng)
        clips[i] = (np.clip(buf, -1.0, 1.0) * 32767.0).astype(np.int16)
    return clips


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mix acoustic RIR/background noise and extract openWakeWord (N, 16, 96) float32 embeddings."
    )
    parser.add_argument("--wav_root", type=Path, default=DEFAULT_WAV_ROOT)
    parser.add_argument("--rir_dir", type=Path, default=DEFAULT_RIR_DIR)
    parser.add_argument("--bg_dir", type=Path, default=DEFAULT_BG_DIR)
    parser.add_argument("--clip_len", type=int, default=32000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_bg_rir", action="store_true", help="Disable MIT RIR and background clip mixing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py_rng = random.Random(args.seed)
    use_bg_rir = not args.no_bg_rir

    if not args.wav_root.is_dir():
        raise FileNotFoundError(f"WAV root directory not found: {args.wav_root}")

    rirs: list[np.ndarray] = []
    bgs: list[np.ndarray] = []
    if use_bg_rir:
        rirs = load_audio_bank(args.rir_dir, "RIR")
        bgs = load_audio_bank(args.bg_dir, "BG")
    else:
        print("[AUG] --no_bg_rir enabled; skipping RIR and background mixing.", flush=True)

    af = AudioFeatures(inference_framework="onnx")

    for split_name, feat_name in SPLITS:
        t0 = time.perf_counter()
        split_dir = args.wav_root / split_name
        clips = prepare_split_audio(split_dir, args.clip_len, rirs, bgs, use_bg_rir, py_rng)
        feats = np.asarray(
            af.embed_clips(clips, batch_size=args.batch_size, ncpu=1),
            dtype=np.float32,
        )
        is_finite = bool(np.isfinite(feats).all())
        if feats.ndim != 3 or tuple(feats.shape[1:]) != EXPECTED_SHAPE_TAIL:
            raise ValueError(
                f"{split_name}: unexpected embedding shape {feats.shape}, expected (N, {EXPECTED_SHAPE_TAIL[0]}, {EXPECTED_SHAPE_TAIL[1]})"
            )
        if not is_finite:
            raise ValueError(f"{split_name}: non-finite values found in extracted features")

        out_path = args.wav_root / feat_name
        np.save(str(out_path), feats)
        elapsed = time.perf_counter() - t0
        print(
            f"[OK] {split_name} -> {out_path.name} | shape={feats.shape} | dtype={feats.dtype} | "
            f"finite={is_finite} | elapsed={elapsed:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
