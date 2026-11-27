# Biên dịch microbenchmark cho GTX 1650 (Turing, sm_75).
NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ARCH ?= -gencode arch=compute_75,code=sm_75
FLAGS = -O3 -std=c++17 -lineinfo $(ARCH)
BIN = ../build/bench
SRCS = $(wildcard bench/*.cu)
BINS = $(patsubst bench/%.cu,$(BIN)/%,$(SRCS))

all: $(BINS) $(BIN)/reduce $(BIN)/alloc

alloc: $(BIN)/alloc

$(BIN)/alloc: host/size_pool.cu
	@mkdir -p $(BIN)
	$(NVCC) $(FLAGS) -o $@ $<

$(BIN)/reduce: kernels/reduce.cu common.cuh
	@mkdir -p $(BIN)
	$(NVCC) $(FLAGS) -DREDUCE_MAIN -o $@ $<

$(BIN)/%: bench/%.cu common.cuh
	@mkdir -p $(BIN)
	$(NVCC) $(FLAGS) -o $@ $<

clean:
	rm -rf $(BIN)
