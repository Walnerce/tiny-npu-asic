# Tiny NPU ASIC (SystemVerilog → Sky130 GDSII)

A parameterized, INT8 ML inference accelerator designed in synthesizable SystemVerilog and verified bit-for-bit against a quantized PyTorch/NumPy golden model, targeting **OpenLane 2 / LibreLane on Sky130 (130nm)**.

## Architecture
- **Compute Core**: Parameterized `N×N` (default `4×4`, scalable to `8×8`) weight-stationary `INT8 × INT8 → INT32` systolic array with input skew & output deskew shift registers (`rtl/pe.sv`, `rtl/systolic_array.sv`).
- **Post-Processing Unit (PPU)**: Fused INT32 bias add, optional ReLU, and TFLite-style fixed-point requantization (`INT32 → INT8`). *(Next in Phase 2)*
- **Softmax / Attention SFU**: 3-pass LUT-based Softmax on Q3.4 INT8 logits using a 256×16 `EXP_LUT` and MSB-normalized 128×16 `RECIP_LUT`. *(Next in Phase 2)*
- **Host Interface**: 32-bit AMBA AXI4-Lite slave + CSRs + memory-mapped scratchpads. *(Phase 3)*
- **Workload**: Quantized MNIST MLP (`784 → 32 → 16 → 10`, ~25.2 KB INT8 weights).

## Quick Start (macOS / Linux)

```bash
# 1. Install EDA & Python tools (macOS Homebrew example)
brew install verilator
python3 -m venv .venv && source .venv/bin/activate
pip install numpy cocotb torch torchvision

# 2. Run Phase 1 golden model self-tests
make golden

# 3. Train & export quantized MNIST weights + SV LUT package
python3 model/train_mnist_qat.py --epochs 8 --out-dir export

# 4. Run Phase 2 Verilator lint & cocotb verification
make lint N=4
make N=4
make clean-all && make N=8
```

## Roadmap
- [x] **Phase 1**: Bit-exact integer golden model (`model/golden_model.py`) & PyTorch QAT MNIST trainer (`model/train_mnist_qat.py`)
- [/] **Phase 2**: Core compute RTL (`pe.sv`, `systolic_array.sv` done; `ppu.sv` & `sfu_softmax.sv` next) + cocotb unit tests
- [ ] **Phase 3**: Scratchpad buffers, AXI4-Lite slave, controller FSM, end-to-end MNIST simulation
- [ ] **Phase 4**: Sky130 RTL-to-GDSII hardening in OpenLane 2 / LibreLane + `4×4` vs `8×8` PPA study
