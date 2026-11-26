# Host program for the spatial decode kernel: build/bin/spatial_main.
ROOT := $(abspath ../..)
include ../host/host.mk

.DEFAULT_GOAL := spatial_main
.PHONY: spatial_main swsim clean

$(BUILD)/k_spatial.o: $(ROOT)/kernels/spatial/kernel.cpp $(ALL_HDRS)
	@mkdir -p $(BUILD)
	$(TAPA) g++ -- $(GXX_FLAGS) -c $< -o $@

$(BUILD)/spatial_main.o: spatial_main.cpp $(ALL_HDRS)
	@mkdir -p $(BUILD)
	$(TAPA) g++ -- $(GXX_FLAGS) -c $< -o $@

$(BIN)/spatial_main: $(BUILD)/spatial_main.o $(BUILD)/k_spatial.o $(BUILD)/ops.o $(BUILD)/weights.o $(BUILD)/tokenizer.o
	@mkdir -p $(BIN)
	$(TAPA) g++ -- $(GXX_FLAGS) -o $@ $^ $(LIB)

spatial_main: $(BIN)/spatial_main

# Whole model, one kernel call per token, in TAPA software simulation, checked against golden.
swsim: $(BIN)/spatial_main
	$(BIN)/spatial_main --check

clean:
	rm -f $(BIN)/spatial_main $(BUILD)/spatial_main.o $(BUILD)/k_spatial.o
