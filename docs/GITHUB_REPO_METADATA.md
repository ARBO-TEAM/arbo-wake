# GitHub Repository Metadata (`arbo-team`)

Copy-paste metadata and manual `gh` CLI commands for publishing this repository under `arbo-team`.

## Suggested Repository Name Options

- `arbo-wake` (short, matches `hai arbo` branding and live demo URL)
- `openwakeword-id-tcn` (descriptive for openWakeWord and TCN searchers)
- `hai-arbo-wake` (explicitly ties to the flagship wake phrase)

## GitHub About Description

```text
Lightweight ONNX-only Indonesian wake-word engine (TCN + GroupNorm, 101 KB, 0.052 ms CPU) built on frozen openWakeWord Google Speech Embeddings, with a 100% local browser demo.
```

Length: `176` characters (under the 350-character GitHub limit).

## GitHub Topics / Tags

```text
wake-word, openwakeword, onnx, onnx-runtime-web, tcn, indonesian, speech-recognition, voice-assistant, edge-ai, pytorch, react, tailwindcss
```

## Release `v0.1.0`

**Title:** `v0.1.0: hai_arbo_tcn_gn ONNX model`

**Release Notes:**

```markdown
Initial public release of `hai_arbo_tcn_gn.onnx`, powered by `TCNWakeWordClassifier` (`GroupNorm(1, C)`, `dropout=0.0`, `23,681` params, `101.3 KB`, ONNX opset 17) built on openWakeWord frozen Google Speech Embeddings (`[batch, 16, 96]` -> `[batch, 1]`).

### Highlights
- `hai_arbo_tcn_gn.onnx`: `0.052 ms` mean CPU latency (`0.053 ms` p95, `0.059 ms` p99), ROC-AUC `0.9911`, synthetic recall `0.827`, FPR `0.010`, precision `0.988`, F1 `0.900`, `0.37` FP/hr @ `0.5` (`4` FPs in `10.70` hrs).
  - Calibrated operating points: `thr@0.5FP/h = 0.473`, `thr@1.0FP/h = 0.259`.
  - Live USB mic smoke test (zero-shot, single speaker): `7/7` detected saying `"hai arbo"`, scores `0.503` to `0.868` (peak `0.983`), silence max `0.001`. Multi-speaker evaluation is pending.
- Uses `GroupNorm(1, C)` + `dropout=0.0` to avoid `BatchNorm1d` running-stat skew under class-imbalanced batches (~95.6% negatives) and avoid integer buffer issues during checkpoint averaging.
- Runs 100% locally in the browser demo via ONNX Runtime Web.

### Attached Assets
- `hai_arbo_tcn_gn.onnx` (`101.3 KB`)
- `benchmark_hai_arbo.json`
```

**Exact Assets to Attach:**

1. `output/hai_arbo_tcn_gn.onnx`
2. `output/benchmark_hai_arbo.json`

## Manual `gh` CLI Commands

Run these manually after initializing Git and pushing `main`. Replace `arbo-wake` with your chosen name (for example `arbo-wake`).

```powershell
# 1. Create public repository under arbo-team and push main (run manually)
gh repo create arbo-team/arbo-wake --public --source=. --remote=origin --push

# 2. Set About description, homepage (GitHub Pages URL), and topics
gh repo edit arbo-team/arbo-wake `
  --description "Lightweight ONNX-only Indonesian wake-word engine (TCN + GroupNorm, 101 KB, 0.052 ms CPU) built on frozen openWakeWord Google Speech Embeddings, with a 100% local browser demo." `
  --homepage "https://arbo-team.github.io/arbo-wake/" `
  --add-topic wake-word,openwakeword,onnx,onnx-runtime-web,tcn,indonesian,speech-recognition,voice-assistant,edge-ai,pytorch,react,tailwindcss

# 3. Enable GitHub Pages from GitHub Actions workflow
gh api --method POST `
  -H "Accept: application/vnd.github+json" `
  /repos/arbo-team/arbo-wake/pages `
  -f build_type=workflow

# 4. Tag and create Release v0.1.0 with model and benchmark assets
git tag -a v0.1.0 -m "v0.1.0: hai_arbo_tcn_gn ONNX model"
git push origin v0.1.0

gh release create v0.1.0 `
  --repo arbo-team/arbo-wake `
  --title "v0.1.0: hai_arbo_tcn_gn ONNX model" `
  --notes-file docs/release_notes_v0.1.0.md `
  output/hai_arbo_tcn_gn.onnx `
  output/benchmark_hai_arbo.json
```

Before running step 4, paste the Release Notes markdown block above into a temporary `docs/release_notes_v0.1.0.md` (or pass `--notes "..."` inline).

Also update the placeholder contact emails in `CODE_OF_CONDUCT.md` and `SECURITY.md`, and replace `arbo-wake` in `README.md`.
