# Contributing

Thanks for helping improve Indonesian wake-word detection under `arbo-team`.

## Workflow

1. Fork the repository and create a branch from `main`.
2. Keep each change focused on one model, script, doc, or fix.
3. Use Conventional Commits:
   - `feat:` new wake word, model option, or demo capability
   - `fix:` bug fix in training, export, or inference
   - `docs:` documentation updates
   - `bench:` benchmark runs, calibration updates, or ablation tables
4. Open a pull request against `main` with reproduction commands and benchmark output.

## Adding a New Wake-Word Phrase

1. Create a training config under `configs/<phrase>_tcn_gn.yaml` based on [`configs/hai_arbo_tcn_gn.yaml`](configs/hai_arbo_tcn_gn.yaml).
2. Generate or collect balanced positive and adversarial negative audio clips with stratified train/test splits.
3. Extract `(N, 16, 96)` `float32` embeddings using `scripts/extract_features.py`.
4. Train and export an opset 17 ONNX classifier via `scripts/run_train.py`.
5. Run `scripts/benchmark_onnx.py` before opening your PR and include the resulting metrics summary (size, latency, ROC-AUC, recall, FPR, background FP/hr, and calibrated `thr@0.5FP/h` / `thr@1FP/h`).

## Phonetic Adversarial Negatives

Strong negative coverage matters more than adding more identical positive TTS clips. Include phrases that share:

- **First syllable or greeting:** e.g. for `"hai arbo"`, include `"hai agung"`, `"hai aldo"`, `"hai ardi"`, `"halo"`, `"hei"`.
- **Final syllable or rhyme:** e.g. `"arbo"`, `"turbo"`, `"harbour"`, `"barbo"`, `"kargo"`, `"argo"`.
- **Common Indonesian filler words and partial triggers:** short conversational utterances, TV/podcast speech, and single-word calls.
- **Speaker and pace variation:** slow, fast, casual, and raised-voice variants across male and female voices.

## Recording Clean Real-Mic Clips

Use the recorder inside `hai_arbo_bundle` to capture clean 16 kHz mono PCM16 clips:

```powershell
cd hai_arbo_bundle
make record-pos COUNT=20
make record-neg COUNT=20
make record-bg COUNT=10
```

Or invoke the script directly:

```powershell
python hai_arbo_bundle/record_clips.py --label pos --count 20 --duration 2.24
```

Check the console output after each take:

- Avoid `[WARN: CLIPPED]` (lower mic gain or step back slightly).
- Avoid `[WARN: TERLALU PELAN]` (speak normally closer to the mic or check input device with `--list-devices`).
- Vary room distance, background noise, and intonation across takes.

## Never Commit Large or Private Data

Before pushing, confirm you are NOT committing:

- Personal voice recordings (`recordings/`, `real_recordings/`, `hai_arbo_bundle/recordings/`, or any personal `.wav` files).
- `ACAV100M` or extracted feature arrays (`*.npy`).
- PyTorch checkpoints (`*.pt`) or extra `.onnx` artifacts outside `web/public/models/*.onnx`.
- Local secrets or `.env` files.

Only the tracked browser demo models in `web/public/models/*.onnx` and the reply WAV assets explicitly exempted in `.gitignore` belong in Git.

## Benchmark Gate for PRs

Every model or training change must report output from:

```powershell
python scripts/benchmark_onnx.py `
  --models output/<your_model>.onnx `
  --pos_features data/<phrase>/positive_features_test.npy `
  --neg_features data/<phrase>/negative_features_test.npy `
  --val_fp_features path/to/validation_set_features.npy `
  --json_out output/benchmark_<phrase>.json
```

Include exact numbers from the JSON file in your PR description. If you test on live microphone audio, note the speaker count and environment honestly.
