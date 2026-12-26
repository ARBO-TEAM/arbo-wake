import os

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class ChannelLayerNorm1d(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm1d(num_channels)
    if norm_type == "group":
        return nn.GroupNorm(1, num_channels)
    if norm_type == "layer":
        return ChannelLayerNorm1d(num_channels)
    raise ValueError(f"Unsupported norm_type '{norm_type}'. Expected one of: 'batch', 'group', 'layer'.")


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
        norm_type: str = "batch",
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.depthwise = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = _make_norm(norm_type, out_ch)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.norm(out)
        out = self.act(out)
        out = self.dropout(out)
        return out + self.residual(x)


class TCNWakeWordClassifier(nn.Module):
    """
    Drop-in classifier for openWakeWord speech embeddings.
    Input shape : [batch, 16, 96]
    Output shape: [batch, 1] (probability 0..1)
    """

    def __init__(
        self,
        input_dim: int = 96,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        norm_type: str = "batch",
    ):
        super().__init__()
        self.norm_type = norm_type
        self.dropout_rate = dropout
        self.proj = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1, bias=False),
            _make_norm(norm_type, hidden_dim),
            nn.SiLU(),
        )
        self.tcn = nn.Sequential(
            DepthwiseSeparableConv1d(
                hidden_dim, hidden_dim, kernel_size=3, dilation=1, dropout=dropout, norm_type=norm_type
            ),
            DepthwiseSeparableConv1d(
                hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout, norm_type=norm_type
            ),
            DepthwiseSeparableConv1d(
                hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout, norm_type=norm_type
            ),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 16, 96] -> [B, 96, 16]
        x = x.transpose(1, 2)
        x = self.proj(x)
        x = self.tcn(x)
        # Global Max + Average Pooling over time axis (16 frames)
        max_pool = x.max(dim=-1).values
        avg_pool = x.mean(dim=-1)
        feat = torch.cat([max_pool, avg_pool], dim=-1)
        return self.head(feat)


def export_to_onnx(model: nn.Module, out_path: str, input_shape=(16, 96)) -> str:
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, *input_shape)
    torch.onnx.export(
        model.to("cpu"),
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
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported ONNX model to: {out_path} ({size_kb:.1f} KB)")
    return out_path


if __name__ == "__main__":
    for norm_type in ("batch", "group", "layer"):
        net = TCNWakeWordClassifier(norm_type=norm_type)
        n_params = sum(p.numel() for p in net.parameters())
        int_buffers = [k for k, b in net.named_buffers() if not b.is_floating_point()]
        if norm_type in ("group", "layer"):
            assert not int_buffers, f"Unexpected integer buffers for norm_type={norm_type}: {int_buffers}"
        print(f"TCNWakeWordClassifier(norm_type={norm_type}) params: {n_params:,} | int_buffers={int_buffers}")

        onnx_path = f"output/test_tcn_{norm_type}.onnx"
        export_to_onnx(net, onnx_path)

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        for shape in [(1, 16, 96), (4, 16, 96)]:
            sample = np.random.randn(*shape).astype(np.float32)
            out = sess.run(None, {"input": sample})[0]
            print(f"  ONNX smoke test [{norm_type}] shape {shape} -> {out.shape}: {out.ravel()}")
            assert out.shape == (shape[0], 1), f"Unexpected output shape: {out.shape}"
            assert np.all((out >= 0.0) & (out <= 1.0)), f"Output out of [0, 1]: {out}"
    print("Smoke test PASSED.")
