# Shared build rules for kernels/<name>/Makefile (same toolchain setup as the
# ECE 8880 labs). A kernel Makefile sets NAME (file prefix), TOP (kernel
# function) and optionally KERNEL_DEFS / TB_ARGS, then includes this file.
# Every generated file goes to build/kernels/<name>/ (B below); the kernel
# folder keeps only its sources.
XILINX_VERSION := 2024.2
XILINX_ROOT := /tools/Xilinx
export XILINX_VITIS := $(XILINX_ROOT)/Vitis/$(XILINX_VERSION)
export XILINX_HLS := $(XILINX_ROOT)/Vitis_HLS/$(XILINX_VERSION)
export XILINX_VIVADO := $(XILINX_ROOT)/Vivado/$(XILINX_VERSION)
export PLATFORM_REPO_PATHS := /opt/xilinx/platforms
export PATH := $(HOME)/.rapidstream-tapa/usr/bin:$(XILINX_VITIS)/bin:$(XILINX_HLS)/bin:$(XILINX_VIVADO)/bin:$(PATH)
export TAPA_CONCURRENCY ?= 8
SHELL := /bin/bash

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
PLATFORM := xilinx_u55c_gen3x16_xdma_3_202210_1
CLOCK_PERIOD := 3.33
DEFS := -DGPT2_DEFAULT_MODEL_DIR=\"$(ROOT)/models\" -DGPT2_DEFAULT_DATA_DIR=\"$(ROOT)/data\"
GXX_FLAGS := -w -Wno-psabi -O2 -std=c++17 -I$(XILINX_VITIS)/include $(DEFS) $(KERNEL_DEFS)
LIB := -ltapa -lfrt -lglog -lgflags -lOpenCL
B := $(ROOT)/build/kernels/$(NAME)
TAPA := tapa --work-dir $(B)/work.out
REF_SRCS := $(ROOT)/src/cpu/ops.cpp $(ROOT)/src/common/weights.cpp
HDRS := $(wildcard *.h $(ROOT)/kernels/common/*.h $(ROOT)/src/common/*.h $(ROOT)/src/cpu/*.h) \
        $(ROOT)/data/golden_loader.h

.DEFAULT_GOAL := tb
.PHONY: tb swsim hls cosim hwemu xclbin_hw_emu hw_emu xclbin clean cleanall

$(B)/kernel.o: kernel.cpp $(HDRS) Makefile
	@mkdir -p $(B)
	$(TAPA) g++ -- $(GXX_FLAGS) -c $< -o $@

$(B)/tb.o: tb.cpp $(HDRS) Makefile
	@mkdir -p $(B)
	$(TAPA) g++ -- $(GXX_FLAGS) -c $< -o $@

# CPU reference operators (src/cpu) that the testbench compares against
$(B)/ref.o: $(REF_SRCS) $(HDRS)
	@mkdir -p $(B)
	g++ -O2 -std=c++17 -w -c $(ROOT)/src/cpu/ops.cpp -o $(B)/ref_ops.o
	g++ -O2 -std=c++17 -w $(DEFS) -c $(ROOT)/src/common/weights.cpp -o $(B)/ref_weights.o
	ld -r $(B)/ref_ops.o $(B)/ref_weights.o -o $@

$(B)/tb: $(B)/kernel.o $(B)/tb.o $(B)/ref.o
	$(TAPA) g++ -- $(GXX_FLAGS) -o $@ $^ $(LIB)

tb: $(B)/tb

# software simulation: testbench vs the CPU reference
swsim: $(B)/tb
	$(B)/tb $(TB_ARGS)

# HLS synthesis -> $(B)/$(NAME).xo, reports in $(B)/work.out/report, log in $(B)/hls.log
$(B)/$(NAME).xo: kernel.cpp $(HDRS) Makefile
	@mkdir -p $(B)
	$(TAPA) compile -j 8 --top $(TOP) \
	--platform $(PLATFORM) \
	--clock-period $(CLOCK_PERIOD) \
	$(foreach d,$(KERNEL_DEFS),-c $(d)) \
	$(if $(HLS_CONFIGS),--other-hls-configs "$(HLS_CONFIGS)") \
	-f $< \
	-o $@ 2>&1 | tee $(B)/hls.log; test $${PIPESTATUS[0]} -eq 0

hls: $(B)/$(NAME).xo

# TAPA fast RTL cosimulation of the synthesized kernel (the labs' "hwemu").
cosim: $(B)/tb $(B)/$(NAME).xo
	env -u XILINX_XRT $(B)/tb --bitstream=$(B)/$(NAME).xo $(COSIM_ARGS)

hwemu: cosim

# Vitis hardware emulation: link this one kernel into the U55C shell with the
# HBM placement from src/host/link_config.ini (its nk=/sp= lines for $(TOP)),
# then run the same testbench against the emulated card (XRT + HBM model).
LINK_INI ?= $(ROOT)/src/host/link_config.ini
$(B)/link_hw_emu.ini: $(LINK_INI)
	@mkdir -p $(B)
	{ echo "[connectivity]"; grep -E '^(nk=$(TOP):|sp=$(TOP)_1\.)' $<; } > $@

$(B)/$(NAME).hw_emu.xclbin: $(B)/$(NAME).xo $(B)/link_hw_emu.ini
	v++ -l -t hw_emu --platform $(PLATFORM) --config $(B)/link_hw_emu.ini \
	--temp_dir $(B)/vpp_hw_emu --log_dir $(B)/vpp_hw_emu/logs --report_dir $(B)/vpp_hw_emu/reports \
	-o $@ $< 2>&1 | tee $(B)/vpp_hw_emu.log; test $${PIPESTATUS[0]} -eq 0

$(B)/emconfig.json:
	emconfigutil --platform $(PLATFORM) --od $(B)

xclbin_hw_emu: $(B)/$(NAME).hw_emu.xclbin

hw_emu: $(B)/tb $(B)/$(NAME).hw_emu.xclbin $(B)/emconfig.json
	cd $(B) && XCL_EMULATION_MODE=hw_emu ./tb --bitstream=$(B)/$(NAME).hw_emu.xclbin $(HWEMU_ARGS) \
	2>&1 | tee $(B)/hw_emu_run.log; test $${PIPESTATUS[0]} -eq 0

# Hardware build (synthesis + place and route) -> $(B)/$(NAME).xclbin for the
# board, same HBM placement. Takes hours; log in $(B)/vpp_hw.log, timing and
# utilization reports in $(B)/vpp_hw/reports.
$(B)/link_hw.ini: $(LINK_INI)
	@mkdir -p $(B)
	{ echo "[connectivity]"; grep -E '^(nk=$(TOP):|sp=$(TOP)_1\.)' $<; } > $@

# Kernel clock (MHz), parallel Vivado synthesis jobs (each needs a few GB; the
# workspace memory limit is what counts, not the host's), and implementation
# directives. The 24-PE build failed routing on die-crossing wires (SLL demand
# up to 200% of capacity in some columns between the U55C's three SLRs), so
# placement spreads SLR-crossing nets (SSI_SpreadSLLs) and routing keeps its
# default effort; opt_design is runtime-optimized to save hours.
# Kernel clock: --kernel_frequency alone left place and route constrained to
# the shell's default 100 MHz (10 ns; the first board image auto-scaled to
# 102 MHz), so a pre-placement hook ($(B)/kernel_clk.tcl) redefines the kernel
# clock at KERNEL_FREQ after all platform constraints are loaded. 100 MHz
# reproduces the working 12-PE board image (v1); 250 MHz failed routing
# without a floorplan (results/board_implementation.md).
KERNEL_FREQ ?= 100
# Optional pre-placement die assignment script (e.g. kernels/spatial/floorplan.tcl),
# sourced by the clock hook; empty = Vivado places freely.
FLOORPLAN_TCL ?=
SYNTH_JOBS ?= 2
# PROFILE=1: add AXI interface monitors on every memory port plus an
# accelerator monitor, so a hung kernel's per-port transaction counts can be
# read on the board (xrt-smi examine -r debug-ip-status).
PROFILE ?= 0
PROFILE_FLAGS := $(if $(filter 1,$(PROFILE)),--profile.data all:all:all --profile.exec all:all)
# PHYS_OPT=1: replicate high-fanout drivers after placement and run a
# post-route optimization pass. The floorplanned build's critical paths were
# pipeline enables inside SpAttnHead fanning out to thousands of registers.
PHYS_OPT ?= 0
PHYS_OPT_PROPS := $(if $(filter 1,$(PHYS_OPT)),\
  --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveFanoutOpt \
  --vivado.prop run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED=true \
  --vivado.prop run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore)
IMPL_PROPS := --vivado.prop run.impl_1.STEPS.OPT_DESIGN.ARGS.DIRECTIVE=RuntimeOptimized \
              --vivado.prop run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=SSI_SpreadSLLs \
              $(PHYS_OPT_PROPS)

# Regenerated on every run but only replaced when KERNEL_FREQ (or the template)
# changed, so a new clock target relinks and an unchanged one does not.
$(B)/kernel_clk.tcl: $(ROOT)/kernels/kernel_clk.tcl.in FORCE
	@mkdir -p $(B)
	@sed -e 's/@PERIOD_NS@/$(shell echo "scale=3; 1000/$(KERNEL_FREQ)" | bc)/' \
	     -e 's|@FLOORPLAN_SOURCE@|$(if $(FLOORPLAN_TCL),source $(FLOORPLAN_TCL))|' $< > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

FORCE:

$(B)/$(NAME).xclbin: $(B)/$(NAME).xo $(B)/link_hw.ini $(B)/kernel_clk.tcl
	v++ -l -t hw --platform $(PLATFORM) --config $(B)/link_hw.ini \
	--kernel_frequency $(KERNEL_FREQ) $(IMPL_PROPS) \
	--vivado.prop run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$(B)/kernel_clk.tcl $(PROFILE_FLAGS) \
	--vivado.synth.jobs $(SYNTH_JOBS) --vivado.impl.jobs 1 \
	--temp_dir $(B)/vpp_hw --log_dir $(B)/vpp_hw/logs --report_dir $(B)/vpp_hw/reports \
	-o $@ $< 2>&1 | tee $(B)/vpp_hw.log; test $${PIPESTATUS[0]} -eq 0

xclbin: $(B)/$(NAME).xclbin

clean:
	rm -f $(B)/*.o $(B)/tb

cleanall:
	rm -rf $(B)
