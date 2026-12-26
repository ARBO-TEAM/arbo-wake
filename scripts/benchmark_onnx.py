import argparse
import glob
import json
import os
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf


def _make_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _run_batched(sess: ort.InferenceSession, input_name: str, data: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Run inference in batches; fall back to batch_size=1 if model has static batch dim."""
    data = np.asarray(data, dtype=np.float32)
    n = data.shape[0]
    try:
        outs = []
        for i in range(0, n, batch_size):
            batch = data[i : i + batch_size]
            outs.append(sess.run(None, {input_name: batch})[0].reshape(-1))
        return np.concatenate(outs, axis=0)
    except Exception:
        outs = np.empty(n, dtype=np.float32)
        for i in range(n):
            outs[i] = sess.run(None, {input_name: data[i : i + 1]})[0].reshape(-1)[0]
        return outs


def _compute_roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray):
    n_pos = int(pos_scores.size)
    n_neg = int(neg_scores.size)
    if n_pos == 0 or n_neg == 0:
        return None
    all_scores = np.concatenate([pos_scores, neg_scores]).astype(np.float64)
    labels = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    sorted_labels = labels[order]

    n = sorted_scores.size
    change = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    avg_ranks = 0.5 * (starts + 1 + ends)
    ranks = np.repeat(avg_ranks, ends - starts)

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _calibrate_threshold_at_fp_hr(bg_scores: np.ndarray, hrs: float, target_fp_per_hr: float):
    if bg_scores.size == 0 or hrs <= 0:
        return None
    max_fp = int(np.floor(target_fp_per_hr * hrs))
    s_desc = np.sort(bg_scores.astype(np.float32))[::-1]
    if max_fp <= 0:
        thr = float(np.nextafter(s_desc[0], np.float32(np.inf)))
        return thr, 0, 0.0
    if max_fp >= s_desc.size:
        thr = float(s_desc[-1])
        fp_count = int(s_desc.size)
        return thr, fp_count, float(fp_count / hrs)

    top_slice = s_desc[: max_fp + 1]
    top_unique_asc = np.unique(top_slice)
    for val in top_unique_asc:
        cnt = int(np.sum(top_slice >= val))
        if cnt <= max_fp:
            return float(val), cnt, float(cnt / hrs)

    # More than max_fp background windows share the highest score.
    thr = float(np.nextafter(s_desc[0], np.float32(np.inf)))
    return thr, 0, 0.0


def _operating_point_metrics(
    bg_scores: np.ndarray,
    hrs: float,
    target_fp_per_hr: float,
    syn_pos_scores: np.ndarray = None,
    real_pos_scores: np.ndarray = None,
    real_neg_scores: np.ndarray = None,
):
    cal = _calibrate_threshold_at_fp_hr(bg_scores, hrs, target_fp_per_hr)
    if cal is None:
        return None
    thr, fp_count, fp_per_hr = cal
    entry = {
        "target_fp_per_hr": float(target_fp_per_hr),
        "threshold": thr,
        "bg_fp_count": int(fp_count),
        "bg_fp_per_hr": float(fp_per_hr),
    }
    if syn_pos_scores is not None and syn_pos_scores.size > 0:
        entry["syn_recall"] = float(np.mean(syn_pos_scores >= thr))
    if real_pos_scores is not None and real_pos_scores.size > 0:
        det = int(np.sum(real_pos_scores >= thr))
        entry["real_pos_detected"] = det
        entry["real_pos_total"] = int(real_pos_scores.size)
        entry["real_pos_rate"] = float(det / real_pos_scores.size)
    if real_neg_scores is not None and real_neg_scores.size > 0:
        det = int(np.sum(real_neg_scores >= thr))
        entry["real_neg_detected"] = det
        entry["real_neg_total"] = int(real_neg_scores.size)
        entry["real_neg_rate"] = float(det / real_neg_scores.size)
    return entry


def _eval_real_wavs(model_path: str, wav_dir: str, threshold: float):
    from openwakeword.model import Model as OWWModel

    wav_files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    if not wav_files:
        return None, None

    model_key = os.path.splitext(os.path.basename(model_path))[0]
    oww = OWWModel(wakeword_models=[model_path], inference_framework="onnx")
    if model_key not in oww.models:
        model_key = list(oww.models.keys())[0]

    max_scores = []
    detected = 0
    chunk_size = 1280
    for wf in wav_files:
        oww.reset()
        audio, sr = sf.read(wf, dtype="int16", always_2d=False)
        if audio.ndim > 1:
            audio = audio[:, 0]
        if sr != 16000:
            raise ValueError(f"Expected 16 kHz WAV, got {sr} Hz in {wf}")
        peak = 0.0
        for i in range(0, len(audio) - chunk_size + 1, chunk_size):
            preds = oww.predict(audio[i : i + chunk_size])
            score = float(preds.get(model_key, 0.0))
            if score > peak:
                peak = score
        max_scores.append(peak)
        if peak >= threshold:
            detected += 1

    scores_arr = np.asarray(max_scores, dtype=np.float32)
    summary = {
        "n_files": len(wav_files),
        "n_detected": int(detected),
        "detect_rate": float(detected / len(wav_files)),
        "avg_max_score": float(np.mean(scores_arr)),
    }
    return summary, scores_arr


def benchmark_model(
    model_path: str,
    runs: int = 1000,
    warmup: int = 100,
    pos_features: np.ndarray = None,
    neg_features: np.ndarray = None,
    val_fp_features: np.ndarray = None,
    real_pos_dir: str = None,
    real_neg_dir: str = None,
    threshold: float = 0.5,
    val_batch_size: int = 2048,
):
    sess = _make_session(model_path)
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 16, 96).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: dummy})

    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    result = {
        "model": os.path.basename(model_path),
        "path": os.path.abspath(model_path),
        "size_kb": float(os.path.getsize(model_path) / 1024.0),
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
    }

    syn_pos_scores = None
    syn_neg_scores = None
    bg_fp_scores = None
    bg_fp_hrs = 0.0
    real_pos_scores = None
    real_neg_scores = None

    if pos_features is not None and neg_features is not None:
        syn_pos_scores = np.asarray(
            _run_batched(sess, input_name, pos_features, batch_size=val_batch_size),
            dtype=np.float32,
        )
        syn_neg_scores = np.asarray(
            _run_batched(sess, input_name, neg_features, batch_size=val_batch_size),
            dtype=np.float32,
        )
        tp = int(np.sum(syn_pos_scores >= threshold))
        fn = int(np.sum(syn_pos_scores < threshold))
        fp = int(np.sum(syn_neg_scores >= threshold))
        tn = int(np.sum(syn_neg_scores < threshold))
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        result["synthetic_val"] = {
            "threshold": threshold,
            "n_pos": int(len(syn_pos_scores)),
            "n_neg": int(len(syn_neg_scores)),
            "recall": float(recall),
            "fpr": float(fpr),
            "precision": float(precision),
            "f1": float(f1),
            "mean_pos_score": float(np.mean(syn_pos_scores)),
            "mean_neg_score": float(np.mean(syn_neg_scores)),
        }

    if val_fp_features is not None:
        window = 16
        windows = np.lib.stride_tricks.sliding_window_view(val_fp_features, window, axis=0)
        windows = np.ascontiguousarray(windows[:-1].transpose(0, 2, 1))
        bg_fp_scores = np.asarray(
            _run_batched(sess, input_name, windows, batch_size=val_batch_size),
            dtype=np.float32,
        ).reshape(-1)
        fp_count = int(np.sum(bg_fp_scores >= threshold))
        bg_fp_hrs = float(val_fp_features.shape[0] * 1280 / 16000 / 3600)
        result["val_fp"] = {
            "threshold": threshold,
            "n_windows": int(windows.shape[0]),
            "hours": bg_fp_hrs,
            "fp_count": fp_count,
            "fp_per_hr": float(fp_count / bg_fp_hrs) if bg_fp_hrs > 0 else 0.0,
        }

    if real_pos_dir and os.path.isdir(real_pos_dir):
        r, real_pos_scores = _eval_real_wavs(model_path, real_pos_dir, threshold)
        if r is not None:
            result["real_pos"] = r

    if real_neg_dir and os.path.isdir(real_neg_dir):
        r, real_neg_scores = _eval_real_wavs(model_path, real_neg_dir, threshold)
        if r is not None:
            result["real_neg"] = r

    if (syn_pos_scores is not None and syn_neg_scores is not None) or bg_fp_scores is not None:
        op = {}
        if syn_pos_scores is not None and syn_neg_scores is not None:
            op["roc_auc"] = _compute_roc_auc(syn_pos_scores, syn_neg_scores)
        if bg_fp_scores is not None:
            op["at_1fp_per_hr"] = _operating_point_metrics(
                bg_fp_scores,
                bg_fp_hrs,
                1.0,
                syn_pos_scores=syn_pos_scores,
                real_pos_scores=real_pos_scores,
                real_neg_scores=real_neg_scores,
            )
            op["at_0_5fp_per_hr"] = _operating_point_metrics(
                bg_fp_scores,
                bg_fp_hrs,
                0.5,
                syn_pos_scores=syn_pos_scores,
                real_pos_scores=real_pos_scores,
                real_neg_scores=real_neg_scores,
            )
        result["operating_points"] = op

    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark openWakeWord ONNX classifiers on CPU.")
    parser.add_argument("--models", nargs="+", required=True, help="Paths to .onnx models.")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--pos_features", type=str, default=None, help="Path to positive_features_test.npy.")
    parser.add_argument("--neg_features", type=str, default=None, help="Path to negative_features_test.npy.")
    parser.add_argument("--val_fp_features", type=str, default=None, help="Path to validation_set_features.npy.")
    parser.add_argument("--real_pos_dir", type=str, default=None, help="Directory of real positive WAV clips.")
    parser.add_argument("--real_neg_dir", type=str, default=None, help="Directory of real negative/nearmiss WAV clips.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--val_batch_size", type=int, default=2048)
    parser.add_argument("--json_out", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    pos_features = np.load(args.pos_features) if args.pos_features else None
    neg_features = np.load(args.neg_features) if args.neg_features else None
    val_fp_features = np.load(args.val_fp_features) if args.val_fp_features else None

    results = []
    for m in args.models:
        if not os.path.exists(m):
            print(f"[SKIP] Not found: {m}")
            continue
        results.append(
            benchmark_model(
                m,
                runs=args.runs,
                warmup=args.warmup,
                pos_features=pos_features,
                neg_features=neg_features,
                val_fp_features=val_fp_features,
                real_pos_dir=args.real_pos_dir,
                real_neg_dir=args.real_neg_dir,
                threshold=args.threshold,
                val_batch_size=args.val_batch_size,
            )
        )

    # Print latency table
    print("\n=== Latency & Size (CPU, 1 thread) ===")
    print(f"{'Model':<28} | {'Size (KB)':>9} | {'Mean (ms)':>9} | {'P50 (ms)':>8} | {'P95 (ms)':>8} | {'P99 (ms)':>8}")
    print("-" * 86)
    for r in results:
        print(
            f"{r['model']:<28} | {r['size_kb']:>9.1f} | {r['mean_ms']:>9.3f} | "
            f"{r['p50_ms']:>8.3f} | {r['p95_ms']:>8.3f} | {r['p99_ms']:>8.3f}"
        )

    # Print synthetic validation table if computed
    if any("synthetic_val" in r for r in results):
        print(f"\n=== Synthetic Validation (threshold={args.threshold}) ===")
        print(
            f"{'Model':<28} | {'Recall':>7} | {'FPR':>7} | {'Prec':>7} | {'F1':>7} | {'PosAvg':>7} | {'NegAvg':>7}"
        )
        print("-" * 86)
        for r in results:
            sv = r.get("synthetic_val")
            if not sv:
                continue
            print(
                f"{r['model']:<28} | {sv['recall']:>7.3f} | {sv['fpr']:>7.3f} | "
                f"{sv['precision']:>7.3f} | {sv['f1']:>7.3f} | {sv['mean_pos_score']:>7.3f} | {sv['mean_neg_score']:>7.3f}"
            )

    # Print long-form FP validation table if computed
    if any("val_fp" in r for r in results):
        print(f"\n=== Long-Form Background FP Validation (threshold={args.threshold}) ===")
        print(f"{'Model':<28} | {'Hours':>7} | {'FP Count':>9} | {'FP/hr':>8}")
        print("-" * 62)
        for r in results:
            vf = r.get("val_fp")
            if not vf:
                continue
            print(f"{r['model']:<28} | {vf['hours']:>7.2f} | {vf['fp_count']:>9d} | {vf['fp_per_hr']:>8.2f}")

    # Print real WAV evaluation if computed
    if any("real_pos" in r or "real_neg" in r for r in results):
        print(f"\n=== Real Audio Evaluation (threshold={args.threshold}) ===")
        print(
            f"{'Model':<28} | {'Pos Rate':>10} | {'Pos Avg':>8} | {'Neg FP':>10} | {'Neg Avg':>8}"
        )
        print("-" * 76)
        for r in results:
            rp = r.get("real_pos")
            rn = r.get("real_neg")
            pos_str = f"{rp['n_detected']}/{rp['n_files']} ({rp['detect_rate']*100:.0f}%)" if rp else "n/a"
            pos_avg = f"{rp['avg_max_score']:.3f}" if rp else "n/a"
            neg_str = f"{rn['n_detected']}/{rn['n_files']} ({rn['detect_rate']*100:.0f}%)" if rn else "n/a"
            neg_avg = f"{rn['avg_max_score']:.3f}" if rn else "n/a"
            print(f"{r['model']:<28} | {pos_str:>10} | {pos_avg:>8} | {neg_str:>10} | {neg_avg:>8}")

    # Print threshold-independent / operating-point table if computed
    if any("operating_points" in r for r in results):
        print("\n=== Threshold-Independent / Operating-Point Metrics ===")
        print(
            f"{'Model':<28} | {'ROC-AUC':>7} | {'thr@1FP/h':>9} | {'SynRec@1':>8} | "
            f"{'RealPos@1':>9} | {'RealMiss@1':>10} | {'thr@0.5FP/h':>11} | "
            f"{'SynRec@0.5':>10} | {'RealPos@0.5':>11}"
        )
        print("-" * 128)
        for r in results:
            op = r.get("operating_points")
            if not op:
                continue
            auc_val = op.get("roc_auc")
            auc_str = f"{auc_val:.4f}" if auc_val is not None else "n/a"

            p1 = op.get("at_1fp_per_hr") or {}
            thr1 = f"{p1['threshold']:.5f}" if "threshold" in p1 else "n/a"
            sr1 = f"{p1['syn_recall']:.3f}" if "syn_recall" in p1 else "n/a"
            rp1 = (
                f"{p1['real_pos_detected']}/{p1['real_pos_total']}"
                if "real_pos_detected" in p1
                else "n/a"
            )
            rm1 = (
                f"{p1['real_neg_detected']}/{p1['real_neg_total']}"
                if "real_neg_detected" in p1
                else "n/a"
            )

            p05 = op.get("at_0_5fp_per_hr") or {}
            thr05 = f"{p05['threshold']:.5f}" if "threshold" in p05 else "n/a"
            sr05 = f"{p05['syn_recall']:.3f}" if "syn_recall" in p05 else "n/a"
            rp05 = (
                f"{p05['real_pos_detected']}/{p05['real_pos_total']}"
                if "real_pos_detected" in p05
                else "n/a"
            )
            print(
                f"{r['model']:<28} | {auc_str:>7} | {thr1:>9} | {sr1:>8} | "
                f"{rp1:>9} | {rm1:>10} | {thr05:>11} | {sr05:>10} | {rp05:>11}"
            )

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
