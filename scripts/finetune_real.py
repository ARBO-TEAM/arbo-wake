import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.tcn_classifier import TCNWakeWordClassifier, export_to_onnx  # noqa: E402

SR = 16000
TARGET_LEN = 32000
WINDOW_FRAMES = 16
FEAT_DIM = 96
CHUNK_SAMPLES = 1280
HELD_OUT_INDICES = {2, 5, 9}


def pad_or_crop(y: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    if len(y) >= target_len:
        # Keep the tail where the wake phrase completes.
        return y[-target_len:]
    pad = np.zeros(target_len - len(y), dtype=np.float32)
    return np.concatenate([pad, y])


def load_audio_float(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != SR:
        new_len = max(1, int(round(len(y) * SR / sr)))
        y = signal.resample(y, new_len).astype(np.float32)
    return y


def load_audio_int16(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="int16", always_2d=False)
    if y.ndim > 1:
        y = y[:, 0]
    if sr != SR:
        yf = y.astype(np.float32) / 32768.0
        new_len = max(1, int(round(len(yf) * SR / sr)))
        yf = np.clip(signal.resample(yf, new_len), -1.0, 1.0)
        y = (yf * 32767.0).astype(np.int16)
    return y


def augment_real(y: np.ndarray, py_rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    x = y.astype(np.float32, copy=True)
    if py_rng.random() < 0.8:
        factor = py_rng.uniform(0.92, 1.08)
        new_len = max(int(SR * 0.5), int(round(len(x) / factor)))
        x = signal.resample(x, new_len).astype(np.float32)

    peak = float(np.max(np.abs(x)) + 1e-8)
    target_peak = py_rng.uniform(0.06, 0.85)
    x = x * (target_peak / peak)

    if py_rng.random() < 0.5:
        rms = float(np.sqrt(np.mean(x * x) + 1e-9))
        snr_db = py_rng.uniform(18.0, 38.0)
        noise = np_rng.normal(0.0, rms * (10.0 ** (-snr_db / 20.0)), size=len(x)).astype(np.float32)
        x = x + noise

    shift = int(py_rng.uniform(-0.18, 0.10) * SR)
    x = pad_or_crop(x, TARGET_LEN)
    if shift != 0:
        x = np.roll(x, shift)
        if shift > 0:
            x[:shift] = 0.0
        else:
            x[shift:] = 0.0
    return np.clip(x, -1.0, 1.0)


def build_real_pos_features(
    train_files: list[Path],
    py_rng: random.Random,
    np_rng: np.random.Generator,
    n_aug_per_clip: int = 30,
) -> np.ndarray:
    from openwakeword.utils import AudioFeatures

    wavs = []
    for p in train_files:
        y = load_audio_float(p)
        clean = pad_or_crop(y, TARGET_LEN)
        wavs.append((np.clip(clean, -1.0, 1.0) * 32767.0).astype(np.int16))

        peak = float(np.max(np.abs(y)) + 1e-8)
        norm = pad_or_crop(y * (0.6 / peak), TARGET_LEN)
        wavs.append((np.clip(norm, -1.0, 1.0) * 32767.0).astype(np.int16))

        for _ in range(n_aug_per_clip):
            aug = augment_real(y, py_rng, np_rng)
            wavs.append((aug * 32767.0).astype(np.int16))

    batch = np.stack(wavs, axis=0)
    af = AudioFeatures(inference_framework="onnx")
    feats = af.embed_clips(batch, batch_size=32, ncpu=1)
    if feats.ndim != 3 or feats.shape[1:] != (WINDOW_FRAMES, FEAT_DIM):
        raise ValueError(f"Unexpected embedded real feature shape: {feats.shape}")
    return np.asarray(feats, dtype=np.float32)


class ACAVSampler:
    """Memory-mapped negative sampler supporting 3D (M, T, F) and 2D (N, F) arrays."""

    def __init__(self, npy_path: str, window: int = WINDOW_FRAMES, feat_dim: int = FEAT_DIM, n_chunks: int = 16):
        self.arr = np.load(npy_path, mmap_mode="r")
        self.window = window
        self.feat_dim = feat_dim
        self.n_chunks = n_chunks
        self.shape = tuple(self.arr.shape)
        self.dtype = str(self.arr.dtype)

        if self.arr.ndim == 3:
            if self.arr.shape[1] != window or self.arr.shape[2] != feat_dim:
                raise ValueError(f"Unexpected 3D ACAV shape {self.shape}; expected (*, {window}, {feat_dim})")
            self.n_windows = int(self.arr.shape[0])
        elif self.arr.ndim == 2:
            if self.arr.shape[1] != feat_dim:
                raise ValueError(f"Unexpected 2D ACAV shape {self.shape}; expected (*, {feat_dim})")
            self.n_windows = int(self.arr.shape[0] // window)
            if self.n_windows == 0:
                raise ValueError(f"2D ACAV array too short for window={window}: {self.shape}")
        else:
            raise ValueError(f"Unsupported ACAV ndim={self.arr.ndim}, shape={self.shape}")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        # Read contiguous sub-chunks instead of single random rows to keep mmap I/O fast.
        n_chunks = min(self.n_chunks, n)
        base = n // n_chunks
        rem = n % n_chunks
        out = np.empty((n, self.window, self.feat_dim), dtype=np.float32)
        cursor = 0
        for i in range(n_chunks):
            c = base + (1 if i < rem else 0)
            if c > self.n_windows:
                raise ValueError(f"Requested chunk size {c} exceeds available windows {self.n_windows}")
            start = int(rng.integers(0, self.n_windows - c + 1))
            if self.arr.ndim == 3:
                chunk = self.arr[start : start + c]
            else:
                f0 = start * self.window
                f1 = (start + c) * self.window
                chunk = self.arr[f0:f1].reshape(c, self.window, self.feat_dim)
            out[cursor : cursor + c] = np.asarray(chunk, dtype=np.float32)
            cursor += c
        return out


@torch.inference_mode()
def predict_batched(
    model: torch.nn.Module,
    data: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    n = data.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(data[i : i + batch_size], dtype=np.float32)).to(device)
        preds = model(batch).reshape(-1).detach().cpu().numpy()
        out[i : i + len(preds)] = preds
    return out


def evaluate_model(
    model: torch.nn.Module,
    syn_pos_te: np.ndarray,
    syn_neg_te: np.ndarray,
    val_fp_windows: np.ndarray,
    val_fp_hrs: float,
    device: torch.device,
    threshold: float = 0.5,
    batch_size: int = 4096,
) -> dict:
    was_training = model.training
    model.eval()
    pos_scores = predict_batched(model, syn_pos_te, device, batch_size=batch_size)
    neg_scores = predict_batched(model, syn_neg_te, device, batch_size=batch_size)
    bg_scores = predict_batched(model, val_fp_windows, device, batch_size=batch_size)
    if was_training:
        model.train()

    fp_count = int(np.sum(bg_scores >= threshold))
    fp_per_hr = float(fp_count / val_fp_hrs) if val_fp_hrs > 0 else 0.0
    return {
        "syn_recall": float(np.mean(pos_scores >= threshold)),
        "syn_fpr": float(np.mean(neg_scores >= threshold)),
        "syn_pos_avg": float(np.mean(pos_scores)),
        "syn_neg_avg": float(np.mean(neg_scores)),
        "val_fp_count": fp_count,
        "val_fp_hrs": float(val_fp_hrs),
        "val_fp_per_hr": fp_per_hr,
    }


def eval_real_clips(onnx_path: Path, files: list[Path]) -> list[dict]:
    from openwakeword.model import Model as OWWModel

    oww = OWWModel(wakeword_models=[str(onnx_path)], inference_framework="onnx")
    model_key = onnx_path.stem
    if model_key not in oww.models:
        model_key = list(oww.models.keys())[0]

    rows = []
    for p in files:
        audio = load_audio_int16(p)

        oww.reset()
        stream_peak = 0.0
        for i in range(0, len(audio) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES):
            score = float(oww.predict(audio[i : i + CHUNK_SAMPLES]).get(model_key, 0.0))
            if score > stream_peak:
                stream_peak = score

        # Padded clip eval matches openWakeWord's predict_clip default for end-aligned triggers.
        oww.reset()
        padded_preds = oww.predict_clip(audio, padding=1, chunk_size=CHUNK_SAMPLES)
        padded_peak = max((float(d.get(model_key, 0.0)) for d in padded_preds), default=0.0)

        rows.append(
            {
                "file": p.name,
                "stream_score": float(stream_peak),
                "padded_score": float(padded_peak),
            }
        )
    return rows


def _summarize_group(base_rows: list[dict], ft_rows: list[dict], threshold: float = 0.5) -> dict:
    def _stats(rows: list[dict], key: str) -> dict:
        arr = np.asarray([r[key] for r in rows], dtype=np.float32)
        det = int(np.sum(arr >= threshold))
        return {
            "n_files": int(arr.size),
            "n_detected": det,
            "detect_rate": float(det / arr.size) if arr.size else 0.0,
            "avg_score": float(np.mean(arr)) if arr.size else 0.0,
        }

    return {
        "base_stream": _stats(base_rows, "stream_score"),
        "ft_stream": _stats(ft_rows, "stream_score"),
        "base_padded": _stats(base_rows, "padded_score"),
        "ft_padded": _stats(ft_rows, "padded_score"),
    }


def _print_comparison_table(title: str, base_rows: list[dict], ft_rows: list[dict], threshold: float = 0.5) -> None:
    print(f"\n=== {title} ===")
    print(f"{'File':<36} | {'Stream (B->FT)':>17} | {'Padded (B->FT)':>17}")
    print("-" * 76)
    for b, f in zip(base_rows, ft_rows):
        print(
            f"{b['file']:<36} | {b['stream_score']:>7.3f} -> {f['stream_score']:>6.3f} | "
            f"{b['padded_score']:>7.3f} -> {f['padded_score']:>6.3f}"
        )
    s = _summarize_group(base_rows, ft_rows, threshold=threshold)
    print(
        f"{'AVG / DET@0.5':<36} | "
        f"{s['base_stream']['avg_score']:.3f}->{s['ft_stream']['avg_score']:.3f} "
        f"({s['base_stream']['n_detected']}->{s['ft_stream']['n_detected']}/{s['ft_stream']['n_files']}) | "
        f"{s['base_padded']['avg_score']:.3f}->{s['ft_padded']['avg_score']:.3f} "
        f"({s['base_padded']['n_detected']}->{s['ft_padded']['n_detected']}/{s['ft_padded']['n_files']})"
    )


def _derive_base_onnx(base_pt: Path) -> Path:
    name = base_pt.name
    if name.endswith("_best.pt"):
        return base_pt.with_name(name[: -len("_best.pt")] + ".onnx")
    return base_pt.with_suffix(".onnx")


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leak-free fine-tuning of TCNWakeWordClassifier on real recordings."
    )
    parser.add_argument(
        "--base_pt",
        type=str,
        default="output/hai_arbo_tcn_gn_best.pt",
    )
    parser.add_argument("--base_onnx", type=str, default=None)
    parser.add_argument("--out_name", type=str, default="hai_arbo_tcn_gn_ft")
    parser.add_argument("--output_dir", type=str, default=r"E:\test\openwakeup-upgrade\output")
    parser.add_argument("--features_dir", type=str, default="data/hai_arbo")
    parser.add_argument(
        "--acav_npy",
        type=str,
        default=r"E:\test\openwakeup\data\openwakeword_features_ACAV100M_2000_hrs_16bit.npy",
    )
    parser.add_argument(
        "--val_fp_npy",
        type=str,
        default=r"E:\test\openwakeup\data\validation_set_features.npy",
    )
    parser.add_argument("--real_pos_dir", type=str, default="hai_arbo_bundle/recordings/manual_pos")
    parser.add_argument("--real_neg_dir", type=str, default="hai_arbo_bundle/recordings/manual_neg")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--neg_weight", type=float, default=3.0)
    parser.add_argument("--max_val_fp_per_hr", type=float, default=0.5)
    parser.add_argument("--norm_type", type=str, default="group")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    py_rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    base_pt = Path(args.base_pt)
    if not base_pt.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_pt}")
    base_onnx = Path(args.base_onnx) if args.base_onnx else _derive_base_onnx(base_pt)
    if not base_onnx.exists():
        raise FileNotFoundError(f"Base ONNX not found: {base_onnx}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features_dir = Path(args.features_dir)
    det_files = sorted(Path(args.real_pos_dir).glob("*.wav"))
    miss_files = sorted(Path(args.real_neg_dir).glob("*.wav"))
    if not det_files:
        raise FileNotFoundError(f"No WAV files found in real_pos_dir: {args.real_pos_dir}")
    if len(det_files) <= max(HELD_OUT_INDICES):
        raise ValueError(f"Expected > {max(HELD_OUT_INDICES)} detected clips for split, got {len(det_files)}")

    held_out_pos = [p for i, p in enumerate(det_files) if i in HELD_OUT_INDICES]
    train_real_pos = [p for i, p in enumerate(det_files) if i not in HELD_OUT_INDICES]
    print(
        f"Split: {len(train_real_pos)} real train pos | {len(held_out_pos)} real held-out pos "
        f"(indices {sorted(HELD_OUT_INDICES)}) | {len(miss_files)} nearmiss strictly held out"
    )
    print(f"Held-out pos files: {[p.name for p in held_out_pos]}")

    print("Building augmented real positive embeddings (1 clean + 1 norm + 30 aug per train clip) ...")
    real_pos_feats = build_real_pos_features(train_real_pos, py_rng, np_rng, n_aug_per_clip=30)
    print(f"Real pos features: {real_pos_feats.shape} ({real_pos_feats.dtype})")

    syn_pos_tr = np.load(features_dir / "positive_features_train.npy").astype(np.float32, copy=False)
    syn_neg_tr = np.load(features_dir / "negative_features_train.npy").astype(np.float32, copy=False)
    syn_pos_te = np.load(features_dir / "positive_features_test.npy").astype(np.float32, copy=False)
    syn_neg_te = np.load(features_dir / "negative_features_test.npy").astype(np.float32, copy=False)

    val_fp_raw = np.load(args.val_fp_npy)
    val_fp_hrs = float(val_fp_raw.shape[0] * CHUNK_SAMPLES / SR / 3600)
    val_fp_view = np.lib.stride_tricks.sliding_window_view(val_fp_raw, WINDOW_FRAMES, axis=0)
    # Drop final window to match run_train.py/benchmark_onnx.py range(0, N - window, 1).
    val_fp_windows = np.ascontiguousarray(val_fp_view[:-1].transpose(0, 2, 1), dtype=np.float32)
    print(
        f"Unseen FP val: {val_fp_raw.shape} -> {val_fp_windows.shape[0]} windows ({val_fp_hrs:.2f} hrs)"
    )

    acav = ACAVSampler(args.acav_npy, window=WINDOW_FRAMES, feat_dim=FEAT_DIM)
    print(f"ACAV100M mmap: shape={acav.shape} dtype={acav.dtype} n_windows={acav.n_windows}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCNWakeWordClassifier(
        input_dim=FEAT_DIM,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        norm_type=args.norm_type,
    )
    sd = torch.load(str(base_pt), map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)

    n_rp, n_sp, n_sn, n_acav = 16, 32, 64, 1024
    yb_np = np.concatenate(
        [np.ones(n_rp + n_sp, dtype=np.float32), np.zeros(n_sn + n_acav, dtype=np.float32)],
        axis=0,
    )
    yt = torch.from_numpy(yb_np).to(device).unsqueeze(1)

    eval_history = []
    step0_metrics = evaluate_model(model, syn_pos_te, syn_neg_te, val_fp_windows, val_fp_hrs, device)
    step0_metrics["step"] = 0
    step0_metrics["loss"] = None
    eval_history.append(step0_metrics)

    best_step = 0
    best_metrics = dict(step0_metrics)
    best_state = _cpu_state_dict(model)
    best_eligible = step0_metrics["val_fp_per_hr"] <= args.max_val_fp_per_hr

    print(
        f"\n[step    0/{args.steps}] syn_rec={step0_metrics['syn_recall']:.4f} "
        f"syn_fpr={step0_metrics['syn_fpr']:.4f} pos_avg={step0_metrics['syn_pos_avg']:.3f} "
        f"neg_avg={step0_metrics['syn_neg_avg']:.4f} | val_fp={step0_metrics['val_fp_count']} "
        f"({step0_metrics['val_fp_per_hr']:.3f}/hr) | eligible={best_eligible} (baseline)"
    )

    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        idx_rp = np_rng.integers(0, len(real_pos_feats), size=n_rp)
        idx_sp = np_rng.integers(0, len(syn_pos_tr), size=n_sp)
        idx_sn = np_rng.integers(0, len(syn_neg_tr), size=n_sn)
        acav_batch = acav.sample(n_acav, np_rng)

        xb = np.concatenate(
            [real_pos_feats[idx_rp], syn_pos_tr[idx_sp], syn_neg_tr[idx_sn], acav_batch],
            axis=0,
        )
        xt = torch.from_numpy(xb).to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        pred = model(xt)
        p = pred.clamp(1e-6, 1.0 - 1e-6)
        loss = -(args.neg_weight * (1.0 - yt) * torch.log(1.0 - p) + yt * torch.log(p)).mean()
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_model(model, syn_pos_te, syn_neg_te, val_fp_windows, val_fp_hrs, device)
            metrics["step"] = step
            metrics["loss"] = float(loss.item())
            eval_history.append(metrics)

            eligible = metrics["val_fp_per_hr"] <= args.max_val_fp_per_hr
            marker = ""
            if eligible:
                cand_key = (metrics["syn_recall"], -metrics["val_fp_count"])
                best_key = (best_metrics["syn_recall"], -best_metrics["val_fp_count"])
                if (not best_eligible) or (cand_key > best_key):
                    best_eligible = True
                    best_step = step
                    best_metrics = dict(metrics)
                    best_state = _cpu_state_dict(model)
                    marker = " *BEST*"

            print(
                f"[step {step:4d}/{args.steps}] loss={metrics['loss']:.4f} "
                f"syn_rec={metrics['syn_recall']:.4f} syn_fpr={metrics['syn_fpr']:.4f} "
                f"pos_avg={metrics['syn_pos_avg']:.3f} neg_avg={metrics['syn_neg_avg']:.4f} | "
                f"val_fp={metrics['val_fp_count']} ({metrics['val_fp_per_hr']:.3f}/hr){marker}"
            )

    train_seconds = time.perf_counter() - t0
    print(
        f"\nDone in {train_seconds:.1f}s. Selected step={best_step} "
        f"(eligible={best_eligible}, max_val_fp_per_hr={args.max_val_fp_per_hr}): "
        f"syn_rec={best_metrics['syn_recall']:.4f}, "
        f"val_fp={best_metrics['val_fp_count']} ({best_metrics['val_fp_per_hr']:.3f}/hr)"
    )

    out_pt = output_dir / f"{args.out_name}_best.pt"
    out_onnx = output_dir / f"{args.out_name}.onnx"
    meta_path = output_dir / f"{args.out_name}_meta.json"

    export_model = TCNWakeWordClassifier(
        input_dim=FEAT_DIM,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        norm_type=args.norm_type,
    )
    export_model.load_state_dict(best_state)
    export_model.eval()
    torch.save(best_state, str(out_pt))
    print(f"Saved PyTorch checkpoint: {out_pt}")
    export_to_onnx(export_model, str(out_onnx), input_shape=(WINDOW_FRAMES, FEAT_DIM))

    base_train_rows = eval_real_clips(base_onnx, train_real_pos)
    ft_train_rows = eval_real_clips(out_onnx, train_real_pos)
    base_held_rows = eval_real_clips(base_onnx, held_out_pos)
    ft_held_rows = eval_real_clips(out_onnx, held_out_pos)
    base_miss_rows = eval_real_clips(base_onnx, miss_files)
    ft_miss_rows = eval_real_clips(out_onnx, miss_files)

    _print_comparison_table("REAL DETECTED: TRAIN (7 clips)", base_train_rows, ft_train_rows)
    _print_comparison_table("REAL DETECTED: HELD-OUT UNSEEN (3 clips)", base_held_rows, ft_held_rows)
    _print_comparison_table("REAL NEARMISS: HELD-OUT (7 clips)", base_miss_rows, ft_miss_rows)

    def _pair_rows(base_rows: list[dict], ft_rows: list[dict]) -> list[dict]:
        return [
            {
                "file": b["file"],
                "base_stream_score": b["stream_score"],
                "ft_stream_score": f["stream_score"],
                "base_padded_score": b["padded_score"],
                "ft_padded_score": f["padded_score"],
            }
            for b, f in zip(base_rows, ft_rows)
        ]

    meta = {
        "out_name": args.out_name,
        "base_pt": str(base_pt),
        "base_onnx": str(base_onnx),
        "out_pt": str(out_pt),
        "out_onnx": str(out_onnx),
        "out_onnx_size_kb": round(out_onnx.stat().st_size / 1024.0, 2),
        "device": str(device),
        "train_seconds": round(train_seconds, 2),
        "args": vars(args),
        "acav_info": {
            "path": args.acav_npy,
            "shape": list(acav.shape),
            "dtype": acav.dtype,
            "n_windows": acav.n_windows,
        },
        "batch_mix": {
            "real_pos": n_rp,
            "syn_pos_train": n_sp,
            "syn_neg_train": n_sn,
            "acav100m": n_acav,
            "total": n_rp + n_sp + n_sn + n_acav,
        },
        "split": {
            "held_out_indices": sorted(HELD_OUT_INDICES),
            "real_train_files": [p.name for p in train_real_pos],
            "real_held_out_files": [p.name for p in held_out_pos],
            "nearmiss_held_out_files": [p.name for p in miss_files],
            "n_real_pos_augmented": int(real_pos_feats.shape[0]),
        },
        "baseline_step0": step0_metrics,
        "best_step": best_step,
        "best_eligible": best_eligible,
        "best_metrics": best_metrics,
        "eval_history": eval_history,
        "real_eval": {
            "threshold": 0.5,
            "train_detected": {
                "summary": _summarize_group(base_train_rows, ft_train_rows, threshold=0.5),
                "clips": _pair_rows(base_train_rows, ft_train_rows),
            },
            "held_out_detected": {
                "summary": _summarize_group(base_held_rows, ft_held_rows, threshold=0.5),
                "clips": _pair_rows(base_held_rows, ft_held_rows),
            },
            "held_out_nearmiss": {
                "summary": _summarize_group(base_miss_rows, ft_miss_rows, threshold=0.5),
                "clips": _pair_rows(base_miss_rows, ft_miss_rows),
            },
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved metadata: {meta_path}")


if __name__ == "__main__":
    main()
