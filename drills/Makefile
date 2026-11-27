# Bài luyện bấm giờ (khối 24). make 01 / 02 / 03 / 04; SOL=1 để biên dịch đáp án.
NVCC ?= /usr/local/cuda-13.2/bin/nvcc
FLAGS = -O3 -std=c++17 -lineinfo -gencode arch=compute_75,code=sm_75 -I.
OUT = ../build/drills
SRC = $(if $(SOL),solutions/,)
.PHONY: 01 02 03 04 all
all: 01 02 03 04
01 02 03 04:
	@mkdir -p $(OUT)
	$(NVCC) $(FLAGS) -o $(OUT)/$@$(if $(SOL),_sol,) $(SRC)$(notdir $(wildcard $(SRC)$@_*.cu))
