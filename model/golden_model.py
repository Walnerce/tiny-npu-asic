"""Bit-exact integer hardware golden model for the Tiny NPU ASIC.

Mirrors the exact SystemVerilog datapath:
  1. Parameterized N x N weight-stationary INT8 systolic array (INT8 x INT8 -> INT32)
  2. Fused Post-Processing Unit (PPU): INT32 bias add -> optional ReLU -> TFLite-style
     fixed-point requantization ((x * uint16_mult + round) >>> shift + zp) -> INT8 clamp
  3. 3-pass LUT-based Softmax Special Function Unit (SFU) operating on Q3.4 INT8 logits:
     - Pass 1: row max (x_max)
     - Pass 2: 256x16 unsigned Q0.16 exp LUT on (x_max - x_i) + uint32 sum
     - Pass 3: MSB-normalized 128x16 reciprocal LUT + shift-multiply -> Q0.16 / Q0.8 probs

Run directly (`python3 golden_model.py`) to execute bit-exact self-tests and accuracy checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Fixed-point LUT definitions (single source of truth for Python & SV RTL)
# ---------------------------------------------------------------------------

EXP_LUT_SIZE = 256      # Indexed by diff = (x_max - x_i) in [0, 255], Q4.4 input (step 1/16)
EXP_FRAC_BITS = 16      # Q0.16 unsigned output (max 65535 represents ~1.0)
LOGIT_FRAC_BITS = 4     # Q3.4 signed INT8 logits (scale = 1/16 = 0.0625)

RECIP_LUT_BITS = 7      # 128-entry LUT indexed by top 7 fractional bits of normalized sum in [1.0, 2.0)
RECIP_LUT_SIZE = 1 << RECIP_LUT_BITS
RECIP_OUT_BITS = 16     # Q1.15 unsigned output representing 1 / s_norm in (0.5, 1.0]


def build_exp_lut() -> np.ndarray:
    """Build 256-entry uint16 LUT for exp(-k / 16.0) in Q0.16."""
    k = np.arange(EXP_LUT_SIZE, dtype=np.float64)
    vals = np.round(np.exp(-k / float(1 << LOGIT_FRAC_BITS)) * ((1 << EXP_FRAC_BITS) - 1))
    return np.clip(vals, 0, (1 << EXP_FRAC_BITS) - 1).astype(np.uint16)


def build_recip_lut() -> np.ndarray:
    """Build 128-entry uint16 LUT for 1 / s_norm in Q1.15, where s_norm in [1.0, 2.0).

    Uses bin midpoint (1 + (idx + 0.5) / 128) to minimize worst-case quantization error.
    """
    idx = np.arange(RECIP_LUT_SIZE, dtype=np.float64)
    s_mid = 1.0 + (idx + 0.5) / float(RECIP_LUT_SIZE)
    vals = np.round((1.0 / s_mid) * float(1 << (RECIP_OUT_BITS - 1)))
    return np.clip(vals, 0, (1 << RECIP_OUT_BITS) - 1).astype(np.uint16)


EXP_LUT = build_exp_lut()
RECIP_LUT = build_recip_lut()


# ---------------------------------------------------------------------------
# Quantization parameter helpers
# ---------------------------------------------------------------------------

def compute_requant_params(real_scale: float, mult_bits: int = 16) -> Tuple[int, int]:
    """Convert a positive floating-point scale into (quant_mult, quant_shift).

    Finds uint16 `quant_mult` in [2^(mult_bits-1), 2^mult_bits - 1] and `quant_shift`
    in [0, 31] such that quant_mult / (2 ** quant_shift) ~= real_scale.
    """
    if real_scale <= 0.0:
        raise ValueError(f"real_scale must be > 0, got {real_scale}")

    max_mult = (1 << mult_bits) - 1
    min_mult = 1 << (mult_bits - 1)

    shift = 0
    scaled = real_scale
    while scaled < min_mult and shift < 31:
        scaled *= 2.0
        shift += 1
    while scaled > max_mult and shift > 0:
        scaled /= 2.0
        shift -= 1

    quant_mult = int(np.clip(round(scaled), 1, max_mult))
    return quant_mult, shift


# ---------------------------------------------------------------------------
# 1. Parameterized N x N Tiled Weight-Stationary Systolic Array GEMM
# ---------------------------------------------------------------------------

def systolic_gemm_int8(
    act: np.ndarray,
    weight: np.ndarray,
    tile_size: int = 4,
) -> np.ndarray:
    """Bit-exact tiled INT8 x INT8 -> INT32 matrix multiply matching N x N systolic array.

    Args:
        act:    INT8 activation matrix of shape (M, K)
        weight: INT8 weight matrix of shape (K, P)
        tile_size: Systolic array dimension N (e.g., 4 or 8)

    Returns:
        INT32 output matrix of shape (M, P)
    """
    if act.dtype != np.int8 or weight.dtype != np.int8:
        raise TypeError("act and weight must be np.int8")
    if act.ndim != 2 or weight.ndim != 2 or act.shape[1] != weight.shape[0]:
        raise ValueError(f"Incompatible shapes: act {act.shape}, weight {weight.shape}")

    M, K = act.shape
    _, P = weight.shape
    N = tile_size

    # Pad dimensions to multiples of N (mirrors zero-padded host tile loading)
    M_pad = ((M + N - 1) // N) * N
    K_pad = ((K + N - 1) // N) * N
    P_pad = ((P + N - 1) // N) * N

    A_pad = np.zeros((M_pad, K_pad), dtype=np.int8)
    W_pad = np.zeros((K_pad, P_pad), dtype=np.int8)
    A_pad[:M, :K] = act
    W_pad[:K, :P] = weight

    C_pad = np.zeros((M_pad, P_pad), dtype=np.int32)

    for m0 in range(0, M_pad, N):
        for p0 in range(0, P_pad, N):
            # INT32 accumulator buffer holds the N x N output tile across K-tiles
            acc_tile = np.zeros((N, N), dtype=np.int32)
            for k0 in range(0, K_pad, N):
                # Stationary weight tile latched into N x N PE array
                w_tile = W_pad[k0 : k0 + N, p0 : p0 + N].astype(np.int32)
                a_tile = A_pad[m0 : m0 + N, k0 : k0 + N].astype(np.int32)

                # Explicit PE MAC accumulation: psum_out = psum_in + (act * weight)
                for row in range(N):
                    for col in range(N):
                        psum = np.int32(0)
                        for k in range(N):
                            prod = np.int32(int(a_tile[row, k]) * int(w_tile[k, col]))
                            psum = np.int32(int(psum) + int(prod))
                        acc_tile[row, col] = np.int32(int(acc_tile[row, col]) + int(psum))

            C_pad[m0 : m0 + N, p0 : p0 + N] = acc_tile

    return C_pad[:M, :P]


# ---------------------------------------------------------------------------
# 2. Fused Post-Processing Unit (Bias + ReLU + Fixed-Point Requantization)
# ---------------------------------------------------------------------------

def ppu_requantize(
    acc: np.ndarray,
    bias: np.ndarray | None,
    quant_mult: int,
    quant_shift: int,
    quant_zp: int = 0,
    relu_en: bool = True,
) -> np.ndarray:
    """Bit-exact PPU: INT32 acc -> Bias -> ReLU -> Fixed-point Requant -> INT8.

    Hardware arithmetic:
      1. x = int64(acc) + int64(bias)   (33-bit intermediate, clamped to int32)
      2. if relu_en and x < 0: x = 0
      3. prod = x * uint16(quant_mult)  (exact 48-bit signed product)
      4. rounded = (prod + (1 << (shift - 1))) >> shift   (arithmetic right shift)
      5. out = clamp(rounded + quant_zp, -128, 127)
    """
    if acc.dtype != np.int32:
        raise TypeError("acc must be np.int32")
    if not (0 <= quant_mult <= 0xFFFF):
        raise ValueError("quant_mult must fit in uint16")
    if not (0 <= quant_shift <= 31):
        raise ValueError("quant_shift must be in [0, 31]")
    if not (-128 <= quant_zp <= 127):
        raise ValueError("quant_zp must fit in int8")

    x = acc.astype(np.int64)
    if bias is not None:
        if bias.dtype != np.int32:
            raise TypeError("bias must be np.int32")
        x = x + bias.astype(np.int64)

    # Saturate bias-added value to signed 32-bit
    x = np.clip(x, -(1 << 31), (1 << 31) - 1)

    if relu_en:
        x = np.maximum(x, 0)

    prod = x * np.int64(quant_mult)
    if quant_shift > 0:
        round_bias = np.int64(1 << (quant_shift - 1))
        scaled = (prod + round_bias) >> np.int64(quant_shift)
    else:
        scaled = prod

    out = np.clip(scaled + np.int64(quant_zp), -128, 127)
    return out.astype(np.int8)


# ---------------------------------------------------------------------------
# 3. Softmax / Attention Special Function Unit (3-pass Fixed-Point LUT)
# ---------------------------------------------------------------------------

def sfu_softmax_lut(logits_q3_4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact 3-pass LUT Softmax on 1D or 2D (last-axis) Q3.4 INT8 logits.

    Returns:
        probs_q0_16: uint16 probabilities in Q0.16 (0..65535 representing [0.0, 1.0))
        probs_q0_8:  uint8 probabilities in Q0.8  (probs_q0_16 >> 8)
    """
    if logits_q3_4.dtype != np.int8:
        raise TypeError("logits_q3_4 must be np.int8 (Q3.4 fixed-point)")

    orig_1d = logits_q3_4.ndim == 1
    x2d = logits_q3_4[np.newaxis, :] if orig_1d else logits_q3_4
    batch, length = x2d.shape

    probs_q16 = np.zeros((batch, length), dtype=np.uint16)

    for b in range(batch):
        row = x2d[b].astype(np.int32)

        # Pass 1: find maximum logit
        x_max = int(np.max(row))

        # Pass 2: exp LUT lookup + uint32 sum accumulation
        exp_vals = np.zeros(length, dtype=np.uint16)
        sum_exp = 0
        for i in range(length):
            diff = x_max - int(row[i])  # Guaranteed >= 0
            idx = diff if diff < EXP_LUT_SIZE else (EXP_LUT_SIZE - 1)
            e_val = int(EXP_LUT[idx])
            exp_vals[i] = e_val
            sum_exp += e_val

        # Pass 3: MSB-normalized reciprocal LUT
        # sum_exp >= 65535, so msb_pos >= 15
        msb_pos = sum_exp.bit_length() - 1
        # Shift right so MSB sits at bit 15 -> s_norm in [32768, 65535] (Q1.15)
        norm_shift = msb_pos - 15
        s_norm = sum_exp >> norm_shift  # 16-bit value with bit 15 == 1

        # Top RECIP_LUT_BITS fractional bits below bit 15: bits [14 : 15 - RECIP_LUT_BITS]
        lut_idx = (s_norm >> (15 - RECIP_LUT_BITS)) & (RECIP_LUT_SIZE - 1)
        recip_q15 = int(RECIP_LUT[lut_idx])  # Q1.15 representing 1 / (sum_exp / 2^msb_pos)

        # Value math:
        #   exp_vals[i] is e_i * 2^16
        #   sum_exp     is S   * 2^16
        #   s_norm      is (S * 2^16) / 2^norm_shift = S * 2^(16 - norm_shift)
        #   In Q1.15, s_norm represents S * 2^(1 - norm_shift), so
        #   recip_q15 / 2^15 ~= 1 / (S * 2^(1 - norm_shift)) = 2^(norm_shift - 1) / S
        #   Therefore:
        #     (exp_vals[i] * recip_q15) >> (15 + norm_shift - 1)
        #   = (e_i * 2^16 * (2^(14 + norm_shift) / S)) >> (14 + norm_shift)
        #   = (e_i / S) * 2^16  (exact Q0.16!)
        out_shift = 14 + norm_shift
        round_const = 1 << (out_shift - 1)

        for i in range(length):
            prod = int(exp_vals[i]) * recip_q15
            prob = (prod + round_const) >> out_shift
            probs_q16[b, i] = min(prob, 0xFFFF)

    probs_q8 = (probs_q16 >> 8).astype(np.uint8)
    if orig_1d:
        return probs_q16[0], probs_q8[0]
    return probs_q16, probs_q8


# ---------------------------------------------------------------------------
# 4. Multi-Layer Integer MLP Inference Engine
# ---------------------------------------------------------------------------

@dataclass
class QuantLayerParams:
    name: str
    weight: np.ndarray      # INT8, shape (in_features, out_features)
    bias: np.ndarray        # INT32, shape (out_features,)
    quant_mult: int         # uint16
    quant_shift: int        # 0..31
    quant_zp: int           # int8
    relu_en: bool


def run_mlp_golden(
    x_int8: np.ndarray,
    layers: Iterable[QuantLayerParams],
    tile_size: int = 4,
    return_intermediates: bool = False,
):
    """Run full bit-exact integer MLP inference + LUT Softmax."""
    act = x_int8
    trace = {"input": act.copy()}

    for layer in layers:
        acc = systolic_gemm_int8(act, layer.weight, tile_size=tile_size)
        act = ppu_requantize(
            acc=acc,
            bias=layer.bias,
            quant_mult=layer.quant_mult,
            quant_shift=layer.quant_shift,
            quant_zp=layer.quant_zp,
            relu_en=layer.relu_en,
        )
        if return_intermediates:
            trace[f"{layer.name}_acc"] = acc.copy()
            trace[f"{layer.name}_out"] = act.copy()

    probs_q16, probs_q8 = sfu_softmax_lut(act)
    preds = np.argmax(act, axis=-1)

    if return_intermediates:
        trace["logits_q3_4"] = act.copy()
        trace["probs_q16"] = probs_q16.copy()
        trace["probs_q8"] = probs_q8.copy()
        trace["preds"] = preds
        return preds, probs_q16, trace
    return preds, probs_q16


# ---------------------------------------------------------------------------
# 5. SystemVerilog / cocotb Export Helpers
# ---------------------------------------------------------------------------

def export_memh_int8(arr: np.ndarray, path: Path) -> None:
    """Export an INT8 array packed 4 bytes per 32-bit little-endian word for $readmemh."""
    flat = arr.flatten().astype(np.int8).view(np.uint8)
    pad = (-len(flat)) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    words = flat.reshape(-1, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for b0, b1, b2, b3 in words:
            word = int(b0) | (int(b1) << 8) | (int(b2) << 16) | (int(b3) << 24)
            f.write(f"{word:08x}\n")


def export_luts_sv(path: Path) -> None:
    """Emit a synthesizable SystemVerilog package containing EXP_LUT and RECIP_LUT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "// Auto-generated by golden_model.py — do not edit by hand.",
        "package sfu_lut_pkg;",
        f"  localparam int EXP_LUT_SIZE   = {EXP_LUT_SIZE};",
        f"  localparam int RECIP_LUT_SIZE = {RECIP_LUT_SIZE};",
        "",
        "  localparam logic [15:0] EXP_LUT [0:EXP_LUT_SIZE-1] = '{",
    ]
    for i in range(0, EXP_LUT_SIZE, 8):
        chunk = ", ".join(f"16'h{int(v):04x}" for v in EXP_LUT[i : i + 8])
        comma = "," if (i + 8) < EXP_LUT_SIZE else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("  };")
    lines.append("")
    lines.append("  localparam logic [15:0] RECIP_LUT [0:RECIP_LUT_SIZE-1] = '{")
    for i in range(0, RECIP_LUT_SIZE, 8):
        chunk = ", ".join(f"16'h{int(v):04x}" for v in RECIP_LUT[i : i + 8])
        comma = "," if (i + 8) < RECIP_LUT_SIZE else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("  };")
    lines.append("endpackage : sfu_lut_pkg")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def _run_self_tests() -> None:
    rng = np.random.default_rng(42)

    # 1. Verify tiled systolic GEMM matches dense INT32 matmul for N=4 and N=8
    for tile_size in (4, 8):
        A = rng.integers(-128, 128, size=(13, 37), dtype=np.int8)
        W = rng.integers(-128, 128, size=(37, 19), dtype=np.int8)
        ref = A.astype(np.int32) @ W.astype(np.int32)
        dut = systolic_gemm_int8(A, W, tile_size=tile_size)
        assert np.array_equal(ref, dut), f"GEMM mismatch for N={tile_size}"

    # 2. Verify PPU requantization accuracy vs float reference
    acc = rng.integers(-50000, 50000, size=(8, 16), dtype=np.int32)
    bias = rng.integers(-1000, 1000, size=(16,), dtype=np.int32)
    real_scale = 0.00237
    q_mult, q_shift = compute_requant_params(real_scale)
    dut_ppu = ppu_requantize(acc, bias, q_mult, q_shift, quant_zp=0, relu_en=True)
    ref_ppu = np.clip(
        np.round(np.maximum(acc.astype(np.float64) + bias, 0.0) * real_scale),
        -128,
        127,
    ).astype(np.int8)
    max_ppu_err = int(np.max(np.abs(dut_ppu.astype(np.int32) - ref_ppu.astype(np.int32))))
    assert max_ppu_err <= 1, f"PPU rounding error too high: {max_ppu_err}"

    # 3. Verify 3-pass LUT Softmax vs float64 Softmax on random Q3.4 logits
    logits = rng.integers(-128, 128, size=(100, 10), dtype=np.int8)
    probs_q16, _ = sfu_softmax_lut(logits)
    probs_hw = probs_q16.astype(np.float64) / 65536.0

    logits_f = logits.astype(np.float64) / float(1 << LOGIT_FRAC_BITS)
    logits_f -= np.max(logits_f, axis=-1, keepdims=True)
    probs_ref = np.exp(logits_f) / np.sum(np.exp(logits_f), axis=-1, keepdims=True)

    max_softmax_err = float(np.max(np.abs(probs_hw - probs_ref)))
    argmax_match = float(np.mean(np.argmax(probs_q16, axis=-1) == np.argmax(probs_ref, axis=-1)))
    assert max_softmax_err < 0.006, f"Softmax LUT error too high: {max_softmax_err:.5f}"

    # 4. Verify full MNIST-shaped 784 -> 32 -> 16 -> 10 forward pass (N=4 vs N=8 identical)
    x = rng.integers(-128, 128, size=(4, 784), dtype=np.int8)
    layers = [
        QuantLayerParams("fc1", rng.integers(-64, 64, (784, 32), dtype=np.int8),
                         rng.integers(-500, 500, (32,), dtype=np.int32), *compute_requant_params(1 / 512), 0, True),
        QuantLayerParams("fc2", rng.integers(-64, 64, (32, 16), dtype=np.int8),
                         rng.integers(-500, 500, (16,), dtype=np.int32), *compute_requant_params(1 / 256), 0, True),
        QuantLayerParams("fc3", rng.integers(-64, 64, (16, 10), dtype=np.int8),
                         rng.integers(-500, 500, (10,), dtype=np.int32), *compute_requant_params(1 / 256), 0, False),
    ]
    preds4, probs4 = run_mlp_golden(x, layers, tile_size=4)
    preds8, probs8 = run_mlp_golden(x, layers, tile_size=8)
    assert np.array_equal(preds4, preds8) and np.array_equal(probs4, probs8)

    print("All golden_model self-tests PASSED:")
    print(f"  - Tiled GEMM (N=4, N=8): bit-exact match vs INT32 reference")
    print(f"  - PPU Requantize:        max error = {max_ppu_err} LSB (mult={q_mult}, shift={q_shift})")
    print(f"  - SFU Softmax LUT:       max abs prob error = {max_softmax_err:.5f}, argmax match = {argmax_match*100:.1f}%")
    print(f"  - MNIST 784->32->16->10: N=4 and N=8 bit-exact identical")


if __name__ == "__main__":
    _run_self_tests()
