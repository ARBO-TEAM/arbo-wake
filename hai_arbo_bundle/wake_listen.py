import argparse
import sys
import time
import wave
import winsound
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

BASE_DIR = Path(__file__).resolve().parent
WAKE_MODEL = BASE_DIR / "hai_arbo_tcn_gn.onnx"
MELSPEC_MODEL = BASE_DIR / "melspectrogram.onnx"
EMBED_MODEL = BASE_DIR / "embedding_model.onnx"
REPLY_WAV = BASE_DIR / "iya_ada_apa.wav"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms frame expected by openWakeWord
BUFFER_CHUNKS = 28  # ~2.24 seconds rolling window for saving clips


def save_wav(path: Path, chunks: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.concatenate(chunks).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description='Wake word listener for "hai arbo"')
    parser.add_argument("--model", type=str, default=str(WAKE_MODEL), help="Path to wake word .onnx model")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold (0..1)")
    parser.add_argument("--nearmiss", type=float, default=0.15, help="Save near-miss clips at or above this score")
    parser.add_argument("--cooldown", type=float, default=2.5, help="Cooldown seconds after trigger")
    parser.add_argument("--gain", type=float, default=1.0, help="Software mic gain multiplier (ignored if --agc is on)")
    parser.add_argument("--agc", action="store_true", help="Enable streaming Automatic Gain Control for quiet/varying mics")
    parser.add_argument("--agc-target", type=float, default=0.45, help="AGC target peak ratio (0.1..0.9)")
    parser.add_argument("--agc-max-gain", type=float, default=14.0, help="Maximum AGC gain multiplier")
    parser.add_argument("--device", type=int, default=None, help="Optional input microphone device index")
    parser.add_argument("--record-dir", type=str, default="recordings", help="Folder to save real voice clips")
    parser.add_argument("--no-record", action="store_true", help="Disable auto-saving voice clips")
    parser.add_argument("--no-reply", action="store_true", help="Disable playing reply WAV on detection")
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices and exit")
    parser.add_argument("--quiet", action="store_true", help="Hide live rms/score meter")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    wake_model = Path(args.model)
    if not wake_model.is_absolute():
        wake_model = BASE_DIR / wake_model

    for p in (wake_model, MELSPEC_MODEL, EMBED_MODEL):
        if not p.exists():
            print(f"[ERROR] File tidak ditemukan: {p}", file=sys.stderr)
            sys.exit(1)

    play_reply = (not args.no_reply) and REPLY_WAV.exists()
    if not args.no_reply and not REPLY_WAV.exists():
        print(f"[INFO] Reply audio tidak ditemukan ({REPLY_WAV.name}), mode tanpa balasan aktif.")

    rec_root = Path(args.record_dir)
    if not rec_root.is_absolute():
        rec_root = BASE_DIR / rec_root
    det_dir = rec_root / "detected"
    miss_dir = rec_root / "nearmiss"

    dev_idx = args.device if args.device is not None else sd.default.device[0]
    dev_name = sd.query_devices(dev_idx)["name"]

    model = Model(
        wakeword_models=[str(wake_model)],
        inference_framework="onnx",
        melspec_model_path=str(MELSPEC_MODEL),
        embedding_model_path=str(EMBED_MODEL),
    )
    model_key = wake_model.stem
    ring: deque[np.ndarray] = deque(maxlen=BUFFER_CHUNKS)
    last_trigger = 0.0
    last_miss_save = 0.0
    max_score = 0.0
    saved_det = 0
    saved_miss = 0
    tick = 0
    agc_gain = 1.0

    print(f"Mic aktif : [{dev_idx}] {dev_name}")
    mode_str = f"AGC(target={args.agc_target}, max={args.agc_max_gain}x)" if args.agc else f"gain={args.gain}x"
    reply_str = "ON" if play_reply else "OFF"
    print(
        f'Siap mendengarkan "hai arbo" '
        f"(model={wake_model.name}, threshold={args.threshold}, {mode_str}, cooldown={args.cooldown}s, reply={reply_str})"
    )
    if not args.no_record:
        print(f"Auto-rekam: ON -> {rec_root} (detected >= {args.threshold}, nearmiss >= {args.nearmiss})")
    print("Tekan Ctrl+C untuk berhenti.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
            device=dev_idx,
        ) as stream:
            while True:
                audio, _ = stream.read(CHUNK_SAMPLES)
                pcm_raw = np.squeeze(audio).copy()
                pcm_f = pcm_raw.astype(np.float32)

                if args.agc:
                    peak = float(np.max(np.abs(pcm_f)) / 32768.0)
                    # Only raise gain when actual speech/sound is above noise floor
                    if peak > 0.004:
                        desired = min(args.agc_max_gain, args.agc_target / peak)
                        # Fast attack if signal jumps louder, smooth release if quieter
                        alpha = 0.65 if desired < agc_gain else 0.18
                        agc_gain = agc_gain + alpha * (desired - agc_gain)
                    else:
                        agc_gain = max(1.0, agc_gain * 0.92)
                    pcm_f = np.clip(pcm_f * agc_gain, -32768.0, 32767.0)
                elif args.gain != 1.0:
                    pcm_f = np.clip(pcm_f * args.gain, -32768.0, 32767.0)
                pcm_i16 = pcm_f.astype(np.int16)

                # Store raw (unclipped) PCM for clean future training data
                ring.append(pcm_raw)

                rms = float(np.sqrt(np.mean(pcm_f * pcm_f)))
                preds = model.predict(pcm_i16)
                score = float(preds.get(model_key, 0.0))
                if score > max_score:
                    max_score = score

                tick += 1
                if not args.quiet and (tick % 2 == 0 or score >= 0.1):
                    bar_n = int(min(20, rms / 200.0))
                    bar = "#" * bar_n + "." * (20 - bar_n)
                    g_txt = f"g={agc_gain:4.1f}x" if args.agc else f"g={args.gain:4.1f}x"
                    print(
                        f"\r[{bar}] rms={rms:6.0f} {g_txt} score={score:.3f} max={max_score:.3f} det={saved_det} miss={saved_miss}   ",
                        end="",
                        flush=True,
                    )

                now = time.monotonic()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

                if score >= args.threshold and (now - last_trigger) >= args.cooldown:
                    note = ""
                    if not args.no_record and len(ring) >= 10:
                        out_p = det_dir / f"det_{ts}_s{score:.2f}.wav"
                        save_wav(out_p, list(ring))
                        saved_det += 1
                        note = f" | saved {out_p.name}"
                    reply_note = " -> memutar iya_ada_apa.wav" if play_reply else ""
                    print(
                        f"\n[TERDETEKSI] hai arbo (score={score:.3f}){note}{reply_note}",
                        flush=True,
                    )
                    if play_reply:
                        winsound.PlaySound(str(REPLY_WAV), winsound.SND_FILENAME)
                        while stream.read_available >= CHUNK_SAMPLES:
                            stream.read(CHUNK_SAMPLES)
                    ring.clear()
                    model.reset()
                    max_score = 0.0
                    last_trigger = time.monotonic()
                    last_miss_save = last_trigger
                elif (
                    not args.no_record
                    and args.nearmiss <= score < args.threshold
                    and (now - last_miss_save) >= 2.0
                    and (now - last_trigger) >= 1.5
                    and len(ring) >= 15
                ):
                    out_p = miss_dir / f"miss_{ts}_s{score:.2f}.wav"
                    save_wav(out_p, list(ring))
                    saved_miss += 1
                    last_miss_save = now
    except KeyboardInterrupt:
        print(f"\nBerhenti. Skor tertinggi: {max_score:.3f} | tersimpan detected={saved_det}, nearmiss={saved_miss}")


if __name__ == "__main__":
    main()
