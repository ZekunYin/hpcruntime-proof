CXX       ?= g++
MPICXX    ?= mpicxx
USE_MPI   ?= 0
MPIRUN    ?= mpirun
CXXFLAGS  ?= -std=c++17 -O3 -fopenmp -Wall -Wextra -Iinclude

BUILD_DIR := build
LIB_RECON := $(BUILD_DIR)/libmp_reconstruct.a
BENCH_GEMM := $(BUILD_DIR)/bench_reconstruct

.PHONY: all clean runtime test_reconstruct test_runtime

all: $(LIB_RECON) $(BENCH_GEMM) runtime

runtime:
	$(MAKE) -C hpc_runtime all CXX="$(CXX)" MPICXX="$(MPICXX)" USE_MPI="$(USE_MPI)"

test_runtime: runtime
	python3 benchmarks/agentic_rt_demo/run_ablation_suite.py \
	  --sim-bin build/hpc_rt/mpi_cgfdm_rt_node \
	  --agent-bin build/hpc_rt/hpc-rt-agent \
	  --lib-rt build/hpc_rt/libhpc_rt.so \
	  --mpirun "$(MPIRUN)"

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/mp_reconstruct.o: src/reconstruct/mp_reconstruct.cpp include/mp_reconstruct.hpp include/mp_types.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_RECON): $(BUILD_DIR)/mp_reconstruct.o
	ar rcs $@ $^

$(BENCH_GEMM): benchmarks/gemm_reconstruct_bench/bench_reconstruct.cpp $(LIB_RECON)
	$(CXX) $(CXXFLAGS) $< $(LIB_RECON) -o $@

test_reconstruct: $(BENCH_GEMM)
	./$(BENCH_GEMM)

clean:
	rm -rf $(BUILD_DIR)
