# openwakeup-upgrade (`arbo-team`)

Lightweight ONNX-only Indonesian wake-word engine for **"hai arbo"**, built on frozen Google Speech Embeddings from [openWakeWord](https://github.com/dscripka/openWakeWord) (Apache-2.0). The classifier head is `TCNWakeWordClassifier`, a compact 1D depthwise-separable temporal convolutional network using `GroupNorm(1, C)` (`101.3 KB`, `23,681` parameters, `0.052 ms` mean CPU inference).

> **Bahasa Indonesia:** Engine wake-word Bahasa Indonesia **"hai arbo"** berbasis ONNX (tanpa `tflite-runtime`) dengan arsitektur **TCN-GroupNorm** (`101.3 KB`, `23,681` parameter). Demo browser berjalan 100% lokal di perangkat pengguna melalui ONNX Runtime Web.

## Live Demo

- **GitHub Pages:** `https://arbo-team.github.io/arbo-wake/`
- Runs 100% client-side in the browser using ONNX Runtime Web and the tracked models in `web/public/models/*.onnx`. No audio leaves your device.

## Benchmark (`hai_arbo_tcn_gn.onnx`)

All numbers below are from `output/benchmark_hai_arbo.json`, measured with single-thread CPU ONNX Runtime on `300` synthetic positive and `300` synthetic negative clips, plus `481,329` background windows (`10.70` hours) from `validation_set_features.npy`.

| Metric | Value |
| --- | ---: |
| Model size | `101.3 KB` (`103,717` bytes) |
| Parameters | `23,681` |
| ONNX opset | `17` |
| Latency (mean / p50 / p95 / p99) | `0.052` / `0.052` / `0.053` / `0.059 ms` |
| ROC-AUC | `0.9911` |
| Synthetic recall @ `0.5` | `0.827` |
| Synthetic FPR @ `0.5` | `0.010` |
| Synthetic precision @ `0.5` | `0.988` |
| Synthetic F1 @ `0.5` | `0.900` |
| Mean score (pos / neg) | `0.818` / `0.011` |
| Background FP/hr @ `0.5` | `0.37` (`4` FPs in `10.70` hrs) |
| Calibrated `thr@0.5FP/h` | `0.473` (`0.47` FP/hr, `5` FPs, syn recall `0.827`) |
| Calibrated `thr@1.0FP/h` | `0.259` (`0.93` FP/hr, `10` FPs, syn recall `0.873`) |

**Live USB microphone smoke test (zero-shot):** On an initial live test saying `"hai arbo"` into a USB microphone, the model triggered `7/7` times with scores in `0.503` to `0.868` (peak `0.983`), while silence stayed at max `0.001`. This is a single-speaker smoke check only. Multi-speaker real-world evaluation across varied rooms, devices, and accents is still pending.

## Why `GroupNorm(1, C)` + `dropout=0.0`

Under openWakeWord's class-imbalanced training batches (`ACAV100M_sample=1024`, `adversarial_negative=50`, `positive=50`, `max_negative_weight=1500`), negative examples make up `~95.6%` (`1,074/1,124`) of every batch:

- **No running-stat skew (`GroupNorm(1, C)`):** `BatchNorm1d` tracks running mean and variance across the batch, which get skewed toward dominant negative background frames rather than sparse positive speech activations. `GroupNorm(1, C)` normalizes per sample without running statistics, keeping train and inference behavior consistent.
- **Clean checkpoint averaging:** `BatchNorm1d` includes an integer `num_batches_tracked` buffer that breaks naive floating-point checkpoint averaging (patched for compatibility in [`scripts/run_train.py`](scripts/run_train.py)). `GroupNorm(1, C)` has no integer buffers.
- **Preserved capacity (`dropout=0.0`):** Avoiding activation dropout in a compact `23,681`-parameter head prevents underfitting and suppressed positive logits.

## ONNX Contract (Opset 17)

`hai_arbo_tcn_gn.onnx` is a drop-in head for openWakeWord's frozen speech embedding backbone (`melspectrogram.onnx` + `embedding_model.onnx`):

- **Opset:** `17` (`dynamo=False`, constant folding enabled)
- **Input:** `input`, shape `[batch_size, 16, 96]`, dtype `float32` (16 frames of 96-dim embeddings, 80 ms hop)
- **Output:** `output`, shape `[batch_size, 1]`, dtype `float32` (sigmoid probability in `[0, 1]`)

## Quick Start

### 1. Run Live Microphone Demo (`hai_arbo_bundle`)

```powershell
cd hai_arbo_bundle
make install
make run
```

Common targets in [`hai_arbo_bundle/Makefile`](hai_arbo_bundle/Makefile):

- `make run` (default threshold `0.5`, AGC enabled)
- `make run-fast` (threshold `0.35`)
- `make run-strict` (threshold `0.65`)
- `make run-silent` (no audio reply)
- `make record-pos` / `make record-neg` / `make record-bg` (record labeled 16 kHz mono PCM16 clips via `record_clips.py`)
- `make devices` (list input microphones)

### 2. Run Browser Demo Locally (`web`)

```powershell
cd web
bun install
bun run dev
```

### 3. Reproduce Training Pipeline

Download the precomputed background features from Hugging Face (`davidscripka/openwakeword_features`):

- `openwakeword_features_ACAV100M_2000_hrs_16bit.npy`
- `validation_set_features.npy`

Update the paths in [`configs/hai_arbo_tcn_gn.yaml`](configs/hai_arbo_tcn_gn.yaml) if your files live outside `E:/test/openwakeup/data/`.

```powershell
# 1. Generate multi-voice Indonesian TTS dataset (add --skip_edge for local Piper only)
python scripts/generate_hai_arbo_tts.py --out_root data/hai_arbo

# 2. Extract (N, 16, 96) float32 openWakeWord embeddings with RIR and background mixing
python scripts/extract_features.py `
  --wav_root data/hai_arbo `
  --rir_dir path/to/mit_rirs `
  --bg_dir path/to/background_clips

# 3. Train and export ONNX opset 17 classifier
python scripts/run_train.py --training_config configs/hai_arbo_tcn_gn.yaml

# 4. Benchmark latency, synthetic metrics, background FP/hr, and calibrated thresholds
python scripts/benchmark_onnx.py `
  --models output/hai_arbo_tcn_gn.onnx `
  --pos_features data/hai_arbo/positive_features_test.npy `
  --neg_features data/hai_arbo/negative_features_test.npy `
  --val_fp_features path/to/validation_set_features.npy `
  --json_out output/benchmark_hai_arbo.json

# 5. Optional: leak-free fine-tuning on labeled real microphone clips
python scripts/finetune_real.py `
  --base_pt output/hai_arbo_tcn_gn_best.pt `
  --out_name hai_arbo_tcn_gn_ft `
  --features_dir data/hai_arbo `
  --acav_npy path/to/openwakeword_features_ACAV100M_2000_hrs_16bit.npy `
  --val_fp_npy path/to/validation_set_features.npy `
  --real_pos_dir hai_arbo_bundle/recordings/manual_pos `
  --real_neg_dir hai_arbo_bundle/recordings/manual_neg
```

## Releases and Model Artifacts

Generated datasets, `.npy` feature arrays, PyTorch checkpoints (`.pt`), and raw recordings are excluded via [`.gitignore`](.gitignore). Only the compact browser demo models under `web/public/models/*.onnx` and the reply audio sample (`hai_arbo_bundle/iya_ada_apa.wav`) are tracked in Git. Full model artifacts and benchmark JSONs are distributed via GitHub Releases.

## Contributing, Security, and License

- Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- For vulnerabilities or privacy details, see [SECURITY.md](SECURITY.md).
- Code in this repository is released under the [MIT License](LICENSE).
- Built on [openWakeWord](https://github.com/dscripka/openWakeWord) by David Scripka (Apache-2.0 License) and its frozen Google Speech Embedding backbone (`melspectrogram.onnx` and `embedding_model.onnx`).
