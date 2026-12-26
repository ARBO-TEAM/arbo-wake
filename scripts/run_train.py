import argparse
import copy
import json
import logging
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# --- Windows compatibility patches (matching E:\test\openwakeup\run_train.py) ---
def _sf_load(
    uri,
    frame_offset=0,
    num_frames=-1,
    normalize=True,
    channels_first=True,
    format=None,
    buffer_size=4096,
    backend=None,
):
    data, sr = sf.read(
        str(uri),
        start=frame_offset,
        frames=num_frames,
        dtype="float32" if normalize else "int16",
        always_2d=True,
    )
    tensor = torch.from_numpy(np.ascontiguousarray(data))
    if channels_first:
        tensor = tensor.transpose(0, 1)
    return tensor, sr


def _sf_info(uri, format=None, buffer_size=4096, backend=None):
    info = sf.info(str(uri))
    return SimpleNamespace(
        sample_rate=info.samplerate,
        num_frames=info.frames,
        num_channels=info.channels,
        bits_per_sample=16,
        encoding=info.subtype,
    )


torchaudio.load = _sf_load
torchaudio.info = _sf_info

try:
    import torch_audiomentations.core.composition as _ta_comp
    import torch_audiomentations.core.transforms_interface as _ta_ti

    _orig_ti_init = _ta_ti.BaseWaveformTransform.__init__

    def _patched_ti_init(self, *args, **kwargs):
        kwargs.setdefault("output_type", "tensor")
        return _orig_ti_init(self, *args, **kwargs)

    _ta_ti.BaseWaveformTransform.__init__ = _patched_ti_init

    _orig_comp_init = _ta_comp.BaseCompose.__init__

    def _patched_comp_init(self, *args, **kwargs):
        kwargs.setdefault("output_type", "tensor")
        return _orig_comp_init(self, *args, **kwargs)

    _ta_comp.BaseCompose.__init__ = _patched_comp_init
except Exception:
    pass

_orig_dl_init = torch.utils.data.DataLoader.__init__


def _win_dl_init(self, *args, **kwargs):
    if kwargs.get("num_workers", 0) > 0:
        kwargs["num_workers"] = 0
        kwargs.pop("prefetch_factor", None)
        kwargs.pop("persistent_workers", None)
    return _orig_dl_init(self, *args, **kwargs)


torch.utils.data.DataLoader.__init__ = _win_dl_init

_orig_onnx_export = torch.onnx.export


def _legacy_onnx_export(*args, **kwargs):
    kwargs.setdefault("dynamo", False)
    return _orig_onnx_export(*args, **kwargs)


torch.onnx.export = _legacy_onnx_export
# --- End Windows compatibility patches ---

import openwakeword.train as oww_train  # noqa: E402
from openwakeword.data import mmap_batch_generator  # noqa: E402

from models.tcn_classifier import TCNWakeWordClassifier  # noqa: E402

# Patch openwakeword.train.Model.__init__ to support model_type == "tcn"
_orig_model_init = oww_train.Model.__init__


def _patched_model_init(
    self,
    n_classes=1,
    input_shape=(16, 96),
    model_type="dnn",
    layer_dim=128,
    n_blocks=1,
    seconds_per_example=None,
    tcn_norm="batch",
    tcn_dropout=0.2,
):
    if model_type == "tcn":
        _orig_model_init(
            self,
            n_classes=n_classes,
            input_shape=input_shape,
            model_type="dnn",
            layer_dim=layer_dim,
            n_blocks=n_blocks,
            seconds_per_example=seconds_per_example,
        )
        self.model = TCNWakeWordClassifier(
            input_dim=input_shape[-1],
            hidden_dim=layer_dim,
            dropout=tcn_dropout,
            norm_type=tcn_norm,
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0001)
        self.model_type = "tcn"
    else:
        _orig_model_init(
            self,
            n_classes=n_classes,
            input_shape=input_shape,
            model_type=model_type,
            layer_dim=layer_dim,
            n_blocks=n_blocks,
            seconds_per_example=seconds_per_example,
        )
        self.model_type = model_type


oww_train.Model.__init__ = _patched_model_init


# Patch openwakeword.train.Model.export_model for ONNX opset 17 + dynamic batch
def _patched_export_model(self, model, model_name, output_dir):
    if self.n_classes != 1:
        raise ValueError(
            "Exporting models with more than one class is not supported here. "
            "Use `export_to_onnx` instead."
        )
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{model_name}.onnx")
    logging.info(f"Saving ONNX model as '{out_path}'")
    model_to_save = copy.deepcopy(model).to("cpu")
    model_to_save.eval()
    dummy = torch.randn(1, *self.input_shape)
    torch.onnx.export(
        model_to_save,
        dummy,
        out_path,
        export_params=True,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    return out_path


oww_train.Model.export_model = _patched_export_model


# Patch openwakeword.train.Model.average_models to handle integer BatchNorm buffers (num_batches_tracked)
def _patched_average_models(self, models=None):
    if models is None:
        models = self.best_models
    averaged_model = copy.deepcopy(models[0])
    averaged_dict = averaged_model.state_dict()
    for key in averaged_dict:
        if averaged_dict[key].is_floating_point():
            acc = torch.zeros_like(averaged_dict[key])
            for m in models:
                acc += m.state_dict()[key]
            averaged_dict[key] = acc / len(models)
        else:
            averaged_dict[key] = models[0].state_dict()[key].clone()
    averaged_model.load_state_dict(averaged_dict)
    return averaged_model


oww_train.Model.average_models = _patched_average_models


class _IterDataset(torch.utils.data.IterableDataset):
    def __init__(self, generator):
        self.generator = generator

    def __iter__(self):
        return self.generator


def _to_json_scalar(val):
    if val is None:
        return None
    if isinstance(val, (np.ndarray, torch.Tensor)):
        val = val.item()
    return float(val)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Train openWakeWord classifiers (dnn/rnn/tcn) directly from precomputed .npy features."
    )
    parser.add_argument("--training_config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--features_dir", type=str, default=None, help="Override config features_dir.")
    parser.add_argument("--output_dir", type=str, default=None, help="Override config output_dir.")
    parser.add_argument("--steps", type=int, default=None, help="Override config steps.")
    parser.add_argument(
        "--max_negative_weight",
        type=float,
        default=None,
        help="Override config max_negative_weight.",
    )
    parser.add_argument("--device", type=str, default=None, help="Force device (e.g., cuda:0 or cpu).")
    parser.add_argument(
        "--val_fp_batch_size",
        type=int,
        default=2048,
        help="Batch size for false-positive validation loader (avoids OOM on GPU).",
    )
    args = parser.parse_args()

    with open(args.training_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    features_dir = os.path.abspath(args.features_dir or config["features_dir"])
    output_dir = os.path.abspath(args.output_dir or config.get("output_dir", "./output"))
    os.makedirs(output_dir, exist_ok=True)

    steps = args.steps if args.steps is not None else int(config["steps"])
    model_name = config["model_name"]
    model_type = config["model_type"]
    layer_size = int(config["layer_size"])
    max_negative_weight = (
        args.max_negative_weight
        if args.max_negative_weight is not None
        else config["max_negative_weight"]
    )
    target_fp_per_hour = config["target_false_positives_per_hour"]
    tcn_norm = config.get("tcn_norm", "batch") if model_type == "tcn" else None
    tcn_dropout = float(config.get("tcn_dropout", 0.2)) if model_type == "tcn" else None

    pos_train_path = os.path.join(features_dir, "positive_features_train.npy")
    neg_train_path = os.path.join(features_dir, "negative_features_train.npy")
    pos_test_path = os.path.join(features_dir, "positive_features_test.npy")
    neg_test_path = os.path.join(features_dir, "negative_features_test.npy")

    for p in (pos_train_path, neg_train_path, pos_test_path, neg_test_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required feature file not found: {p}")

    X_val_pos = np.load(pos_test_path)
    X_val_neg = np.load(neg_test_path)
    input_shape = tuple(X_val_pos.shape[1:])
    tcn_info = f" | tcn_norm={tcn_norm} | tcn_dropout={tcn_dropout}" if model_type == "tcn" else ""
    logging.info(
        f"Model: {model_name} | type={model_type} | layer_size={layer_size}"
        f"{tcn_info} | max_negative_weight={max_negative_weight} | input_shape={input_shape}"
    )

    model_kwargs = {}
    if model_type == "tcn":
        model_kwargs["tcn_norm"] = tcn_norm
        model_kwargs["tcn_dropout"] = tcn_dropout
    oww = oww_train.Model(
        n_classes=1,
        input_shape=input_shape,
        model_type=model_type,
        layer_dim=layer_size,
        seconds_per_example=1280 * input_shape[0] / 16000,
        **model_kwargs,
    )
    if args.device is not None:
        oww.device = torch.device(args.device)
    logging.info(f"Using device: {oww.device}")

    n_params = sum(p.numel() for p in oww.model.parameters())
    logging.info(f"Trainable parameters: {n_params:,}")

    # Build training batch generator from config feature_data_files + features_dir
    feature_data_files = dict(config["feature_data_files"])

    def _shape_transform(x, n=input_shape[0]):
        if n > x.shape[1] or n < x.shape[1]:
            x = np.vstack(x)
            return np.array([x[i : i + n, :] for i in range(0, x.shape[0] - n, n)])
        return x

    data_transforms = {key: _shape_transform for key in feature_data_files.keys()}
    label_transforms = {}
    for key in ["positive"] + list(feature_data_files.keys()) + ["adversarial_negative"]:
        if key == "positive":
            label_transforms[key] = lambda x: [1 for _ in x]
        else:
            label_transforms[key] = lambda x: [0 for _ in x]

    feature_data_files["positive"] = pos_train_path
    feature_data_files["adversarial_negative"] = neg_train_path

    batch_generator = mmap_batch_generator(
        feature_data_files,
        n_per_class=config["batch_n_per_class"],
        data_transform_funcs=data_transforms,
        label_transform_funcs=label_transforms,
    )
    X_train = torch.utils.data.DataLoader(
        _IterDataset(batch_generator),
        batch_size=None,
        num_workers=0,
    )

    # Validation set (synthetic pos/neg test clips)
    val_labels = np.hstack((np.ones(X_val_pos.shape[0]), np.zeros(X_val_neg.shape[0]))).astype(np.float32)
    X_val = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(np.vstack((X_val_pos, X_val_neg))),
            torch.from_numpy(val_labels),
        ),
        batch_size=len(val_labels),
    )

    # False-positive validation set (batched to avoid GPU OOM)
    val_fp_raw = np.load(config["false_positive_validation_data_path"])
    val_fp_frames = int(val_fp_raw.shape[0])
    # openWakeWord uses 1280 samples per frame at 16 kHz (80 ms/frame)
    val_fp_hrs_computed = val_fp_frames * 1280 / 16000 / 3600
    logging.info(
        f"FP validation features: {val_fp_raw.shape} -> {val_fp_hrs_computed:.2f} hrs "
        f"(auto_train uses hardcoded 11.3 hrs)"
    )

    window = input_shape[0]
    X_val_fp_windows = np.lib.stride_tricks.sliding_window_view(val_fp_raw, window, axis=0)
    # sliding_window_view on axis=0 yields (N-window+1, F, window); match train.py range(0, N-window, 1)
    X_val_fp_windows = np.ascontiguousarray(X_val_fp_windows[:-1].transpose(0, 2, 1))
    X_val_fp_labels = np.zeros(X_val_fp_windows.shape[0], dtype=np.float32)
    X_val_fp = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(X_val_fp_windows),
            torch.from_numpy(X_val_fp_labels),
        ),
        batch_size=args.val_fp_batch_size,
    )

    t0 = time.perf_counter()
    best_model = oww.auto_train(
        X_train=X_train,
        X_val=X_val,
        false_positive_val_data=X_val_fp,
        steps=steps,
        max_negative_weight=max_negative_weight,
        target_fp_per_hour=target_fp_per_hour,
    )
    train_seconds = time.perf_counter() - t0
    logging.info(f"Training completed in {train_seconds:.1f}s")

    # Save PyTorch weights
    pt_path = os.path.join(output_dir, f"{model_name}_best.pt")
    torch.save(best_model.state_dict(), pt_path)
    logging.info(f"Saved PyTorch checkpoint to '{pt_path}'")

    # Export ONNX (opset 17, dynamic batch)
    onnx_path = oww.export_model(model=best_model, model_name=model_name, output_dir=output_dir)
    onnx_size_kb = os.path.getsize(onnx_path) / 1024.0

    # Extract final/best validation metrics from history
    hist_recall = oww.history.get("val_recall", [])
    hist_fp = oww.history.get("val_fp_per_hr", [])
    hist_acc = oww.history.get("val_accuracy", [])

    meta = {
        "model_name": model_name,
        "model_type": model_type,
        "layer_size": layer_size,
        "input_shape": list(input_shape),
        "num_params": int(n_params),
        "steps": int(steps),
        "max_negative_weight": max_negative_weight,
        "target_fp_per_hour": target_fp_per_hour,
        "device": str(oww.device),
        "train_seconds": round(train_seconds, 2),
        "onnx_path": onnx_path,
        "onnx_size_kb": round(onnx_size_kb, 2),
        "pt_path": pt_path,
        "val_fp_frames": val_fp_frames,
        "val_fp_hrs_computed": round(val_fp_hrs_computed, 4),
        "val_fp_hrs_auto_train": 11.3,
        "best_val_recall": _to_json_scalar(oww.best_val_recall),
        "best_val_accuracy": _to_json_scalar(oww.best_val_accuracy),
        "best_val_fp": _to_json_scalar(oww.best_val_fp),
        "history_min_val_fp_per_hr": _to_json_scalar(min(hist_fp)) if hist_fp else None,
        "history_max_val_recall": _to_json_scalar(max(hist_recall)) if hist_recall else None,
        "history_last_val_recall": _to_json_scalar(hist_recall[-1]) if hist_recall else None,
        "history_last_val_accuracy": _to_json_scalar(hist_acc[-1]) if hist_acc else None,
        "history_last_val_fp_per_hr": _to_json_scalar(hist_fp[-1]) if hist_fp else None,
    }
    if model_type == "tcn":
        meta["tcn_norm"] = tcn_norm
        meta["tcn_dropout"] = tcn_dropout
    meta_path = os.path.join(output_dir, f"{model_name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logging.info(f"Saved training metadata to '{meta_path}'")


if __name__ == "__main__":
    main()
