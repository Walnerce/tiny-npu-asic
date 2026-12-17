"""Train, quantize, and export a hardware-friendly MNIST MLP for the Tiny NPU ASIC.

Architecture: 784 -> 32 (ReLU) -> 16 (ReLU) -> 10 (Q3.4 logits -> LUT Softmax)
  - Total INT8 weights: 784*32 + 32*16 + 16*10 = 25,760 bytes (~25.2 KB)
  - All hidden dims (784, 32, 16) are multiples of both N=4 and N=8 systolic tile sizes.
  - Final layer output scale is locked to 1/16 (0.0625) so INT8 logits are natively Q3.4
    for the hardware LUT Softmax SFU with zero extra scaling.

Usage (requires torch + torchvision):
    python3 train_mnist_qat.py --epochs 8 --out-dir export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from golden_model import (
    LOGIT_FRAC_BITS,
    QuantLayerParams,
    compute_requant_params,
    export_luts_sv,
    export_memh_int8,
    run_mlp_golden,
)


# ---------------------------------------------------------------------------
# Fake-Quantized Linear Layer (Straight-Through Estimator for QAT)
# ---------------------------------------------------------------------------

def fake_quant_symmetric_int8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    x_q = q * scale
    return x + (x_q - x).detach()


class TinyMNISTMLP(nn.Module):
    """Hardware-aligned 3-layer MLP with fake-quantization hooks for QAT."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 10)
        self.qat_enabled = False

        # Calibration running max buffers for symmetric activation scales
        self.register_buffer("act_max_in", torch.tensor(1.0))
        self.register_buffer("act_max_1", torch.tensor(1.0))
        self.register_buffer("act_max_2", torch.tensor(1.0))

    def _quant_linear(
        self,
        x: torch.Tensor,
        layer: nn.Linear,
        act_scale: torch.Tensor,
        apply_relu: bool,
        out_max_buf: torch.Tensor | None = None,
        fixed_out_scale: float | None = None,
    ) -> torch.Tensor:
        if self.qat_enabled:
            w_scale = torch.clamp(layer.weight.detach().abs().max() / 127.0, min=1e-6)
            w = fake_quant_symmetric_int8(layer.weight, w_scale)
            x_q = fake_quant_symmetric_int8(x, act_scale)
            y = F.linear(x_q, w, layer.bias)
        else:
            y = layer(x)

        if apply_relu:
            y = F.relu(y)

        if self.training and out_max_buf is not None:
            with torch.no_grad():
                batch_max = y.detach().abs().max().clamp(min=1e-3)
                out_max_buf.mul_(0.95).add_(0.05 * batch_max)

        if self.qat_enabled and fixed_out_scale is not None:
            y = fake_quant_symmetric_int8(y, torch.tensor(fixed_out_scale, device=y.device))
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # (B, 784), values in [0.0, 1.0]
        s_in = torch.tensor(1.0 / 127.0, device=x.device)

        h1 = self._quant_linear(x, self.fc1, s_in, apply_relu=True, out_max_buf=self.act_max_1)
        s1 = (self.act_max_1 / 127.0).clamp(min=1e-6)

        h2 = self._quant_linear(h1, self.fc2, s1, apply_relu=True, out_max_buf=self.act_max_2)
        s2 = (self.act_max_2 / 127.0).clamp(min=1e-6)

        # Lock final logits to Q3.4 (scale = 1/16) for direct LUT Softmax ingestion
        logits = self._quant_linear(
            h2, self.fc3, s2, apply_relu=False, fixed_out_scale=1.0 / (1 << LOGIT_FRAC_BITS)
        )
        return logits


# ---------------------------------------------------------------------------
# Export to Bit-Exact Hardware Parameters
# ---------------------------------------------------------------------------

def export_quantized_layers(model: TinyMNISTMLP) -> Tuple[List[QuantLayerParams], Dict]:
    """Convert trained PyTorch weights/scales into exact INT8/INT32 hardware parameters."""
    model.eval()
    s_in = 1.0 / 127.0
    s1 = float(model.act_max_1.item()) / 127.0
    s2 = float(model.act_max_2.item()) / 127.0
    s_out = 1.0 / float(1 << LOGIT_FRAC_BITS)  # Q3.4 logits

    specs = [
        ("fc1", model.fc1, s_in, s1, True),
        ("fc2", model.fc2, s1, s2, True),
        ("fc3", model.fc3, s2, s_out, False),
    ]

    hw_layers: List[QuantLayerParams] = []
    meta: Dict = {"architecture": [784, 32, 16, 10], "input_scale": s_in, "layers": []}

    for name, linear, s_x, s_y, relu_en in specs:
        # PyTorch weight is (out, in); hardware systolic GEMM expects (in, out)
        w_f = linear.weight.detach().cpu().numpy().T
        b_f = linear.bias.detach().cpu().numpy()

        s_w = max(float(np.max(np.abs(w_f))) / 127.0, 1e-6)
        w_int8 = np.clip(np.round(w_f / s_w), -127, 127).astype(np.int8)

        # Bias is quantized to accumulator scale (s_x * s_w)
        acc_scale = s_x * s_w
        b_int32 = np.round(b_f / acc_scale).astype(np.int32)

        # Requantization scale converts INT32 accumulator to next-layer INT8 scale s_y
        real_requant_scale = acc_scale / s_y
        q_mult, q_shift = compute_requant_params(real_requant_scale)

        hw_layers.append(
            QuantLayerParams(
                name=name,
                weight=w_int8,
                bias=b_int32,
                quant_mult=q_mult,
                quant_shift=q_shift,
                quant_zp=0,
                relu_en=relu_en,
            )
        )
        meta["layers"].append(
            {
                "name": name,
                "in_features": int(w_int8.shape[0]),
                "out_features": int(w_int8.shape[1]),
                "relu_en": relu_en,
                "quant_mult": q_mult,
                "quant_shift": q_shift,
                "quant_zp": 0,
                "weight_scale": s_w,
                "out_scale": s_y,
            }
        )

    return hw_layers, meta


# ---------------------------------------------------------------------------
# Training, Evaluation, and Vector Export CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export quantized MNIST MLP for Tiny NPU.")
    parser.add_argument("--epochs", type=int, default=8, help="Total training epochs (last half uses QAT)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out-dir", type=Path, default=Path("export"))
    parser.add_argument("--num-vectors", type=int, default=16, help="Test images to export for cocotb")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tfm = transforms.ToTensor()  # Pixel values in [0.0, 1.0] -> exact INT8 [0..127]
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    model = TinyMNISTMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    qat_start = max(1, args.epochs // 2)

    for epoch in range(1, args.epochs + 1):
        if epoch == qat_start:
            model.qat_enabled = True
            for g in opt.param_groups:
                g["lr"] = args.lr * 0.25
            print(f"--- Enabling QAT at epoch {epoch} ---")

        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(imgs), labels)
            loss.backward()
            opt.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                correct += int((model(imgs).argmax(dim=1) == labels).sum().item())
        print(f"Epoch {epoch:2d}/{args.epochs} | PyTorch Test Acc: {100.0 * correct / len(test_ds):.2f}%")

    # Export quantized parameters & evaluate bit-exact hardware golden model on full test set
    hw_layers, meta = export_quantized_layers(model)

    test_imgs = test_ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    test_x_int8 = np.clip(np.round(test_imgs * 127.0), 0, 127).astype(np.int8)
    test_y = test_ds.targets.numpy()

    preds_hw, _ = run_mlp_golden(test_x_int8, hw_layers, tile_size=4)
    hw_acc = 100.0 * float(np.mean(preds_hw == test_y))
    print(f"Bit-Exact Integer Hardware Golden Model Acc (full 10k MNIST): {hw_acc:.2f}%")

    # Save weights, golden traces, .hex memory images, and SV LUT package
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "model_config.json").write_text(json.dumps(meta, indent=2))
    export_luts_sv(args.out_dir / "sfu_lut_pkg.sv")

    npz_dict = {"test_inputs_int8": test_x_int8[: args.num_vectors], "test_labels": test_y[: args.num_vectors]}
    for layer in hw_layers:
        npz_dict[f"{layer.name}_weight"] = layer.weight
        npz_dict[f"{layer.name}_bias"] = layer.bias
        export_memh_int8(layer.weight, args.out_dir / f"{layer.name}_weight.hex")

    _, _, trace = run_mlp_golden(
        test_x_int8[: args.num_vectors], hw_layers, tile_size=4, return_intermediates=True
    )
    for k, v in trace.items():
        npz_dict[f"golden_{k}"] = v

    np.savez(args.out_dir / "mnist_golden_vectors.npz", **npz_dict)
    print(f"Exported weights, .hex images, sfu_lut_pkg.sv, and {args.num_vectors} golden vectors to {args.out_dir}/")


if __name__ == "__main__":
    main()