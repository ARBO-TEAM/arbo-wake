import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf
from piper import PiperVoice, SynthesisConfig
from scipy import signal

DEFAULT_OUT_ROOT = Path(r"E:\test\openwakeup-upgrade\data\hai_arbo")
SR = 16000

PIPER_MODELS = {
    "nina": Path(r"E:\test\tts-test\piper-id-22k\models\nina_22k_final\id_ID-nina-medium.onnx"),
    "ninach": Path(r"E:\test\tts-test\piper-id-22k\models\nina_cheerful_22k_best\id_ID-nina_cheerful-medium.onnx"),
    "ninav3": Path(r"E:\test\tts-test\piper-id-22k\models\nina_v3_ep1077_best\final_candidate\nina_v3_best_fp32.onnx"),
    "omar": Path(r"E:\test\tts-test\piper-id-22k\models\omar_22k_best\id_ID-omar-medium.onnx"),
    "news": Path(r"E:\test\tts-test\supertonic-bima\models\piper_id\id_ID-news_tts-medium.onnx"),
    "arbonina": Path(r"E:\test\tts-test\arboTTS\arbotts_v3_nina_fp32.onnx"),
    "arboomar": Path(r"E:\test\tts-test\arboTTS\arbotts_v3_omar_fp32.onnx"),
}

EDGE_VOICES = [
    ("ardi", "id-ID-ArdiNeural"),
    ("gadis", "id-ID-GadisNeural"),
]

POS_PHRASES = [
    "hai arbo",
    "hai, arbo",
    "hai arbo!",
    "hay arbo",
]

NEG_PHRASES = [
    "hai",
    "arbo",
    "halo",
    "ayo",
    "hai bro",
    "hai karbo",
    "hai turbo",
    "hai arko",
    "hai baro",
    "halo arbo",
    "hai ardi",
    "hai bobo",
    "karbohidrat",
    "harbor",
    "turbo",
    "bobo",
]

PIPER_POS_LENGTH_SCALES = [0.85, 1.0, 1.15]
PIPER_POS_NOISE_SCALES = [0.55, 0.80]
PIPER_NEG_LENGTH_SCALES = [0.85, 1.0, 1.15]
PIPER_NEG_NOISE_SCALES = [0.667]

EDGE_POS_RATES = ["-20%", "-10%", "+0%", "+10%", "+20%"]
EDGE_POS_PITCHES = ["-10Hz", "+0Hz", "+10Hz"]
EDGE_NEG_RATES = ["-15%", "+0%", "+15%"]
EDGE_NEG_PITCHES = ["-10Hz", "+10Hz"]

MAX_CONCURRENCY = 2
REQUEST_DELAY_SEC = 0.25
EDGE_RETRIES = 5


def piper_clip_name(prefix: str, text: str, length_scale: float, noise_scale: float) -> str:
    h = hashlib.md5(f"{prefix}|{text}|{length_scale}|{noise_scale}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{h}.wav"


def edge_clip_name(prefix: str, voice: str, rate: str, pitch: str, text: str) -> str:
    h = hashlib.md5(f"{voice}|{rate}|{pitch}|{text}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{h}.wav"


def convert_to_wav16k(src_path: Path, dst_wav: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-acodec",
            "pcm_s16le",
            str(dst_wav),
        ],
        check=True,
    )


def synth_piper_batch(
    prefix: str,
    voice: PiperVoice,
    items: list[tuple[str, float, float]],
    out_dir: Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "tmp.wav"
        for text, ls, ns in items:
            out_wav = out_dir / piper_clip_name(prefix, text, ls, ns)
            if out_wav.exists() and out_wav.stat().st_size > 1000:
                ok += 1
                continue
            cfg = SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=0.8)
            with wave.open(str(tmp_wav), "wb") as wf:
                voice.synthesize_wav(text, wf, syn_config=cfg)
            convert_to_wav16k(tmp_wav, out_wav)
            ok += 1
    return ok


def generate_piper_base(base_pos_dir: Path, base_neg_dir: Path) -> None:
    pos_items = [
        (t, ls, ns)
        for t in POS_PHRASES
        for ls in PIPER_POS_LENGTH_SCALES
        for ns in PIPER_POS_NOISE_SCALES
    ]
    neg_items = [
        (t, ls, ns)
        for t in NEG_PHRASES
        for ls in PIPER_NEG_LENGTH_SCALES
        for ns in PIPER_NEG_NOISE_SCALES
    ]

    for prefix, model_path in PIPER_MODELS.items():
        if not model_path.exists():
            print(f"[PIPER][SKIP] Missing model: {model_path}", flush=True)
            continue
        print(f"[PIPER] Loading {prefix}: {model_path.name}", flush=True)
        voice = PiperVoice.load(str(model_path))
        p_ok = synth_piper_batch(prefix, voice, pos_items, base_pos_dir)
        n_ok = synth_piper_batch(prefix, voice, neg_items, base_neg_dir)
        print(f"[PIPER] {prefix}: pos={p_ok}/{len(pos_items)}, neg={n_ok}/{len(neg_items)}", flush=True)


async def synth_edge_one(
    sem: asyncio.Semaphore,
    py_rng: random.Random,
    voice: str,
    rate: str,
    pitch: str,
    text: str,
    out_wav: Path,
    retries: int = EDGE_RETRIES,
) -> bool:
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return True
    async with sem:
        for attempt in range(1, retries + 1):
            tmp_mp3 = None
            try:
                await asyncio.sleep(REQUEST_DELAY_SEC + py_rng.uniform(0.05, 0.25))
                fd, tmp_name = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
                tmp_mp3 = Path(tmp_name)
                comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
                await comm.save(str(tmp_mp3))
                if tmp_mp3.stat().st_size < 500:
                    raise RuntimeError("Empty TTS output")
                convert_to_wav16k(tmp_mp3, out_wav)
                return True
            except Exception as exc:
                if attempt == retries:
                    print(f"[EDGE][FAIL] {out_wav.name} ({voice} {rate} {pitch} '{text}'): {exc}", flush=True)
                    return False
                await asyncio.sleep(1.2 * attempt + py_rng.uniform(0.2, 0.8))
            finally:
                if tmp_mp3 and tmp_mp3.exists():
                    try:
                        tmp_mp3.unlink()
                    except OSError:
                        pass
    return False


async def generate_edge_set(
    label: str,
    items: list[tuple[str, str, str, str, str]],
    out_dir: Path,
    py_rng: random.Random,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = []
    paths = []
    for prefix, voice, rate, pitch, text in items:
        out_wav = out_dir / edge_clip_name(prefix, voice, rate, pitch, text)
        paths.append(out_wav)
        tasks.append(synth_edge_one(sem, py_rng, voice, rate, pitch, text, out_wav))

    print(f"[EDGE] Synthesizing {len(tasks)} {label} base clips -> {out_dir}", flush=True)
    done = 0
    ok = 0
    for coro in asyncio.as_completed(tasks):
        res = await coro
        done += 1
        if res:
            ok += 1
        if done % 40 == 0 or done == len(tasks):
            print(f"[EDGE] {label}: {done}/{len(tasks)} done ({ok} ok)", flush=True)
    valid = [p for p in paths if p.exists() and p.stat().st_size > 1000]
    print(f"[EDGE] {label}: {len(valid)}/{len(tasks)} valid base clips ready", flush=True)
    return len(valid)


async def generate_edge_base(base_pos_dir: Path, base_neg_dir: Path, py_rng: random.Random) -> None:
    pos_items = [
        (prefix, voice, rate, pitch, text)
        for prefix, voice in EDGE_VOICES
        for rate in EDGE_POS_RATES
        for pitch in EDGE_POS_PITCHES
        for text in POS_PHRASES
    ]
    neg_items = [
        (prefix, voice, rate, pitch, text)
        for prefix, voice in EDGE_VOICES
        for rate in EDGE_NEG_RATES
        for pitch in EDGE_NEG_PITCHES
        for text in NEG_PHRASES
    ]
    await generate_edge_set("positive", pos_items, base_pos_dir, py_rng)
    await generate_edge_set("negative", neg_items, base_neg_dir, py_rng)


def trim_silence(y: np.ndarray, top_db: float = 35.0, pad_ms: int = 80) -> np.ndarray:
    peak = np.max(np.abs(y))
    if peak < 1e-6:
        return y
    thresh = peak * (10.0 ** (-top_db / 20.0))
    idx = np.where(np.abs(y) > thresh)[0]
    if idx.size == 0:
        return y
    pad = int(SR * pad_ms / 1000)
    start = max(0, int(idx[0]) - pad)
    end = min(len(y), int(idx[-1]) + pad)
    return y[start:end]


def pink_noise(n: int, np_rng: np.random.Generator) -> np.ndarray:
    white = np_rng.normal(0.0, 1.0, size=n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    y = signal.lfilter(b, a, white).astype(np.float32)
    return y / float(np.std(y) + 1e-8)


def apply_simple_reverb(x: np.ndarray, py_rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    rt60 = py_rng.uniform(0.08, 0.28)
    ir_len = int(SR * rt60)
    if ir_len < 64:
        return x
    t = np.arange(ir_len, dtype=np.float32) / SR
    ir = np_rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    ir /= float(np.sqrt(np.sum(ir * ir) + 1e-9))
    y = signal.fftconvolve(x, ir, mode="full")[: len(x) + int(SR * 0.08)].astype(np.float32)
    wet = py_rng.uniform(0.15, 0.45)
    padded = np.zeros_like(y)
    padded[: len(x)] = x
    return (1.0 - wet) * padded + wet * y


def apply_mic_bandpass(x: np.ndarray, py_rng: random.Random) -> np.ndarray:
    low = py_rng.uniform(140.0, 380.0)
    high = py_rng.uniform(3800.0, 7200.0)
    sos = signal.butter(3, [low, high], btype="bandpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def augment_waveform(y: np.ndarray, py_rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    x = y.astype(np.float32, copy=True)

    # Slight speed/pitch perturbation via resampling (factor 0.88 - 1.12)
    if py_rng.random() < 0.85:
        factor = py_rng.uniform(0.88, 1.12)
        new_len = max(int(SR * 0.2), int(round(len(x) / factor)))
        if new_len != len(x):
            x = signal.resample(x, new_len).astype(np.float32)

    # Synthetic room reverb (~35%)
    if py_rng.random() < 0.35:
        x = apply_simple_reverb(x, py_rng, np_rng)

    # Cheap mic / phone bandpass coloration (~30%)
    if py_rng.random() < 0.30:
        x = apply_mic_bandpass(x, py_rng)

    # Subtle EQ tilt (1-pole high/low emphasis, ~45%)
    if py_rng.random() < 0.45:
        alpha = py_rng.uniform(-0.35, 0.35)
        if alpha > 0:
            x = np.append(x[0], x[1:] - alpha * x[:-1]).astype(np.float32)
        else:
            x = signal.lfilter([1.0 + alpha], [1.0, alpha], x).astype(np.float32)

    # Pink or white noise (~60%)
    if py_rng.random() < 0.60:
        rms = float(np.sqrt(np.mean(x * x) + 1e-9))
        snr_db = py_rng.uniform(18.0, 40.0)
        noise_std = rms * (10.0 ** (-snr_db / 20.0))
        if py_rng.random() < 0.7:
            noise = pink_noise(len(x), np_rng) * noise_std
        else:
            noise = np_rng.normal(0.0, noise_std, size=len(x)).astype(np.float32)
        x = x + noise

    # Soft clipping saturation (~15%)
    if py_rng.random() < 0.15:
        drive = py_rng.uniform(1.3, 2.2)
        peak = float(np.max(np.abs(x)) + 1e-6)
        x = np.tanh((x / peak) * drive) / np.tanh(drive) * peak

    # Random leading / trailing silence padding
    lead = int(SR * py_rng.uniform(0.02, 0.18))
    trail = int(SR * py_rng.uniform(0.02, 0.20))
    x = np.concatenate([np.zeros(lead, dtype=np.float32), x, np.zeros(trail, dtype=np.float32)])

    # Random gain with peak safety
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = x * (py_rng.uniform(0.32, 0.95) / peak)

    return np.clip(x, -1.0, 1.0)


def stratified_split_multivoice(
    base_dir: Path,
    py_rng: random.Random,
    test_ratio: float = 0.2,
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(base_dir.glob("*.wav")):
        if p.stat().st_size <= 1000:
            continue
        voice = p.name.split("_", 1)[0]
        groups[voice].append(p)

    train_groups: dict[str, list[Path]] = {}
    test_groups: dict[str, list[Path]] = {}
    for voice, paths in sorted(groups.items()):
        py_rng.shuffle(paths)
        n_test = max(1, int(round(len(paths) * test_ratio)))
        if len(paths) > 1 and n_test >= len(paths):
            n_test = len(paths) - 1
        test_groups[voice] = paths[:n_test]
        train_groups[voice] = paths[n_test:]
    return train_groups, test_groups


def load_group_cache(groups: dict[str, list[Path]]) -> dict[str, list[np.ndarray]]:
    cache: dict[str, list[np.ndarray]] = {}
    for voice, paths in sorted(groups.items()):
        arrs = []
        for p in paths:
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if sr != SR:
                y = signal.resample(y, max(1, int(round(len(y) * SR / sr)))).astype(np.float32)
            arrs.append(trim_silence(y))
        if arrs:
            cache[voice] = arrs
    return cache


def build_balanced_split(
    name: str,
    groups: dict[str, list[Path]],
    target: int,
    out_dir: Path,
    py_rng: random.Random,
    np_rng: np.random.Generator,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.wav"):
        p.unlink()

    cache = load_group_cache(groups)
    voices = sorted(cache.keys())
    if not voices:
        raise RuntimeError(f"No valid base clips available to build split '{name}'.")

    counts: dict[str, int] = defaultdict(int)
    written = 0

    # Write clean copies round-robin across voices first (up to target)
    max_len = max(len(cache[v]) for v in voices)
    for idx in range(max_len):
        for v in voices:
            if written >= target:
                break
            if idx < len(cache[v]):
                y = cache[v][idx]
                peak = float(np.max(np.abs(y)))
                y_norm = y * (0.85 / peak) if peak > 1e-6 else y
                sf.write(str(out_dir / f"{name}_{written:04d}.wav"), np.clip(y_norm, -1.0, 1.0), SR, subtype="PCM_16")
                counts[v] += 1
                written += 1

    # Fill remainder round-robin across voices so Piper & Edge voices are evenly represented
    v_idx = 0
    while written < target:
        v = voices[v_idx % len(voices)]
        v_idx += 1
        y = cache[v][py_rng.randrange(len(cache[v]))]
        y_aug = augment_waveform(y, py_rng, np_rng)
        sf.write(str(out_dir / f"{name}_{written:04d}.wav"), y_aug, SR, subtype="PCM_16")
        counts[v] += 1
        written += 1

    print(f"[AUG] {name}: {written} wavs | per voice: {dict(sorted(counts.items()))}", flush=True)
    return dict(sorted(counts.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multi-voice 'hai arbo' TTS dataset (7 Piper + 2 Edge-TTS) with balanced splits."
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--skip_edge", action="store_true", help="Skip Edge-TTS synthesis (local Piper voices only).")
    parser.add_argument("--pos_train", type=int, default=1500)
    parser.add_argument("--pos_test", type=int, default=300)
    parser.add_argument("--neg_train", type=int, default=1500)
    parser.add_argument("--neg_test", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py_rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    out_root: Path = args.out_root
    base_pos_dir = out_root / "_base_positive"
    base_neg_dir = out_root / "_base_negative"
    split_dirs = {
        "positive_train": out_root / "positive_train",
        "positive_test": out_root / "positive_test",
        "negative_train": out_root / "negative_train",
        "negative_test": out_root / "negative_test",
    }
    target_counts = {
        "positive_train": args.pos_train,
        "positive_test": args.pos_test,
        "negative_train": args.neg_train,
        "negative_test": args.neg_test,
    }

    out_root.mkdir(parents=True, exist_ok=True)
    base_pos_dir.mkdir(parents=True, exist_ok=True)
    base_neg_dir.mkdir(parents=True, exist_ok=True)

    generate_piper_base(base_pos_dir, base_neg_dir)

    if args.skip_edge:
        print("[EDGE][SKIP] --skip_edge enabled; skipping Edge-TTS synthesis.", flush=True)
    else:
        asyncio.run(generate_edge_base(base_pos_dir, base_neg_dir, py_rng))

    pos_tr, pos_te = stratified_split_multivoice(base_pos_dir, py_rng, test_ratio=0.2)
    neg_tr, neg_te = stratified_split_multivoice(base_neg_dir, py_rng, test_ratio=0.2)

    if not pos_tr or not pos_te or not neg_tr or not neg_te:
        print("ERROR: Insufficient base clips to create stratified train/test splits.", file=sys.stderr)
        sys.exit(1)

    report = {
        "seed": args.seed,
        "skip_edge": args.skip_edge,
        "positive_phrases": POS_PHRASES,
        "negative_phrases": NEG_PHRASES,
        "target_counts": target_counts,
        "base_counts": {
            "positive_train": {k: len(v) for k, v in pos_tr.items()},
            "positive_test": {k: len(v) for k, v in pos_te.items()},
            "negative_train": {k: len(v) for k, v in neg_tr.items()},
            "negative_test": {k: len(v) for k, v in neg_te.items()},
        },
        "output_counts": {
            "positive_train": build_balanced_split(
                "positive_train", pos_tr, target_counts["positive_train"], split_dirs["positive_train"], py_rng, np_rng
            ),
            "positive_test": build_balanced_split(
                "positive_test", pos_te, target_counts["positive_test"], split_dirs["positive_test"], py_rng, np_rng
            ),
            "negative_train": build_balanced_split(
                "negative_train", neg_tr, target_counts["negative_train"], split_dirs["negative_train"], py_rng, np_rng
            ),
            "negative_test": build_balanced_split(
                "negative_test", neg_te, target_counts["negative_test"], split_dirs["negative_test"], py_rng, np_rng
            ),
        },
    }

    report_path = out_root / "voice_split_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
