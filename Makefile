# Tiny NPU ASIC — Verification & Lint Makefile
# Usage:
#   make golden          # Run Python bit-exact golden model self-tests
#   make lint            # Run Verilator lint (-Wall) on RTL
#   make sim-sa          # Run cocotb systolic array tests (default N=4)
#   make sim-sa N=8      # Run cocotb systolic array tests with N=8

N ?= 4
SIM ?= verilator
TOPLEVEL_LANG ?= verilog

RTL_DIR := $(PWD)/rtl
TB_DIR  := $(PWD)/tb

VERILOG_SOURCES := $(RTL_DIR)/pe.sv $(RTL_DIR)/systolic_array.sv
TOPLEVEL        := systolic_array
MODULE          := test_systolic_array

COMPILE_ARGS += -GN=$(N)
EXTRA_ARGS   += --trace --trace-structs -Wall

export PYTHONPATH := $(TB_DIR):$(PWD)/model:$(PYTHONPATH)

.PHONY: golden lint clean-all

golden:
	python3 model/golden_model.py

lint:
	verilator --lint-only -Wall -GN=$(N) $(VERILOG_SOURCES) --top-module $(TOPLEVEL)

clean-all:
	rm -rf sim_build results.xml *.vcd *.fst __pycache__ tb/__pycache__ model/__pycache__

# Delegate sim target to cocotb if installed
ifneq ($(shell python3 -c "import cocotb_tools.config as c; print(c.makefiles_dir)" 2>/dev/null),)
include $(shell python3 -c "import cocotb_tools.config as c; print(c.makefiles_dir)")/Makefile.sim
else ifneq ($(shell cocotb-config --makefiles 2>/dev/null),)
include $(shell cocotb-config --makefiles)/Makefile.sim
endif
