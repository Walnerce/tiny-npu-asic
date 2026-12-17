"""cocotb verification suite for systolic_array.sv against golden_model.py.

Tests:
  1. Single N x N matrix multiply (bit-exact vs golden_model.systolic_gemm_int8)
  2. Back-to-back streaming M x N multiply (verifies 1 output row/cycle throughput)
  3. Full tiled arbitrary-size GEMM (13x37 @ 37x19) matching golden_model bit-for-bit
"""

from __future__ import annotations

import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge
import numpy as np

# Allow importing model/golden_model.py from repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "model") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model"))

from golden_model import systolic_gemm_int8


def pack_int8_row(vec: np.ndarray) -> int:
    """Pack a 1D int8 vector into a little-endian integer for flat SV port."""
    val = 0
    for i, x in enumerate(vec):
        val |= (int(x) & 0xFF) << (8 * i)
    return val


def unpack_int32_row(packed: int, n: int) -> np.ndarray:
    """Unpack a flat little-endian N*32-bit SV output into a 1D np.int32 array."""
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        u = (packed >> (32 * i)) & 0xFFFFFFFF
        if u & 0x80000000:
            u -= 0x100000000
        out[i] = u
    return out


async def reset_dut(dut) -> None:
    dut.rst_n.value = 0
    dut.weight_we.value = 0
    dut.weight_in.value = 0
    dut.en.value = 0
    dut.in_valid.value = 0
    dut.act_in.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def load_weights(dut, w_tile: np.ndarray) -> None:
    """Shift an N x N INT8 weight tile into the array (row N-1 first down to row 0)."""
    n = w_tile.shape[0]
    dut.en.value = 0
    dut.in_valid.value = 0
    dut.weight_we.value = 1

    for r in range(n - 1, -1, -1):
        dut.weight_in.value = pack_int8_row(w_tile[r])
        await RisingEdge(dut.clk)

    dut.weight_we.value = 0
    dut.weight_in.value = 0


async def run_tile_gemm(dut, a_mat: np.ndarray, w_tile: np.ndarray) -> np.ndarray:
    """Load w_tile (N x N) and stream a_mat (M x N), returning M x N INT32 result."""
    m, n = a_mat.shape
    latency = 2 * n - 1

    await load_weights(dut, w_tile)

    dut.en.value = 1
    outputs = []

    # Stream M input rows followed by (latency) flush cycles
    for cyc in range(m + latency):
        if cyc < m:
            dut.in_valid.value = 1
            dut.act_in.value = pack_int8_row(a_mat[cyc])
        else:
            dut.in_valid.value = 0
            dut.act_in.value = 0

        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(dut.out_valid.value) == 1:
            outputs.append(unpack_int32_row(int(dut.psum_out.value), n))

    await RisingEdge(dut.clk)
    dut.en.value = 0

    assert len(outputs) == m, f"Expected {m} valid output rows, got {len(outputs)}"
    return np.vstack(outputs)


@cocotb.test()
async def test_single_tile_gemm(dut) -> None:
    """Verify a single N x N INT8 matrix multiply against golden_model."""
    n = int(dut.N.value)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset_dut(dut)

    rng = np.random.default_rng(123)
    a = rng.integers(-128, 128, size=(n, n), dtype=np.int8)
    w = rng.integers(-128, 128, size=(n, n), dtype=np.int8)

    got = await run_tile_gemm(dut, a, w)
    exp = systolic_gemm_int8(a, w, tile_size=n)
    assert np.array_equal(got, exp), f"Mismatch!\nGot:\n{got}\nExp:\n{exp}"


@cocotb.test()
async def test_streaming_batch_gemm(dut) -> None:
    """Verify back-to-back streaming of 12 rows (M > N) at 1 row/cycle throughput."""
    n = int(dut.N.value)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset_dut(dut)

    rng = np.random.default_rng(456)
    a = rng.integers(-128, 128, size=(12, n), dtype=np.int8)
    w = rng.integers(-128, 128, size=(n, n), dtype=np.int8)

    got = await run_tile_gemm(dut, a, w)
    exp = systolic_gemm_int8(a, w, tile_size=n)
    assert np.array_equal(got, exp), f"Streaming mismatch!\nGot:\n{got}\nExp:\n{exp}"


@cocotb.test()
async def test_tiled_arbitrary_gemm(dut) -> None:
    """Verify full K-tiled GEMM on non-multiple dimensions (13x37 @ 37x19)."""
    n = int(dut.N.value)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset_dut(dut)

    rng = np.random.default_rng(789)
    m, k, p = 13, 37, 19
    a = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    w = rng.integers(-128, 128, size=(k, p), dtype=np.int8)

    k_pad = ((k + n - 1) // n) * n
    p_pad = ((p + n - 1) // n) * n
    a_pad = np.zeros((m, k_pad), dtype=np.int8)
    w_pad = np.zeros((k_pad, p_pad), dtype=np.int8)
    a_pad[:m, :k] = a
    w_pad[:k, :p] = w

    c_pad = np.zeros((m, p_pad), dtype=np.int32)
    for p0 in range(0, p_pad, n):
        acc = np.zeros((m, n), dtype=np.int32)
        for k0 in range(0, k_pad, n):
            a_slice = a_pad[:, k0 : k0 + n]
            w_tile = w_pad[k0 : k0 + n, p0 : p0 + n]
            acc += await run_tile_gemm(dut, a_slice, w_tile)
        c_pad[:, p0 : p0 + n] = acc

    got = c_pad[:m, :p]
    exp = systolic_gemm_int8(a, w, tile_size=n)
    assert np.array_equal(got, exp), "Tiled arbitrary-dimension GEMM mismatch!"
